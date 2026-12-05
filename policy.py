"""Task-level reuse: answer an incoming task from a verified earlier one, or decline.

A reuse decision has three gates, and all three must pass:

1. Retrieval. The task's text is MinHashed (3-word shingles, 128 hashes) and looked up
   in an LSH index of every verified record. Only LSH candidates are considered.
2. Validation. A candidate must agree with the task on the dataset's decisive visible
   fields after normalisation (the rule each INSTRUCTIONS.md publishes). This is what
   rejects hard negatives that read the same but differ in one field: another platform,
   another scenario, another status word, another year.
3. Similarity. The estimated Jaccard must reach a threshold calibrated per dataset from
   the visible history alone: among history records that share the decisive fields but
   carry different verified answers (twins the validator cannot separate), take the
   highest similarity and add a margin. Where the history has no such pair, the fields
   decide identity and the threshold falls to a floor that only filters LSH noise.

Finally the surviving candidates must agree on one answer, and no conflicting candidate
may sit within the margin of the best one. Anything else runs the agent. New answers are
indexed only through `add`, which the runner calls after the verifier passed.
"""

import json
import os
import re
import time

from minhash import LSHIndex, MinHasher

FLOOR = 0.20        # lowest threshold: below it LSH candidates are mostly unrelated records
MARGIN = 0.10       # added above the highest same-key conflict; about 2 std of a 128-hash estimate
BANDS = 64          # 64 bands x 2 rows: a pair at J = 0.2 is a candidate with probability 0.93

_IDENT = re.compile(r"\b(CHG|INC|POL)-\d{3,4}\b|\bREL-\d+\.\d+\b", re.IGNORECASE)
_STATUS_STEMS = [   # docs: status class -> stems, scanned in this order (dataset README)
    ("approved", ("approv", "authoris")), ("rejected", ("reject", "declin")),
    ("request", ("request", "pending")), ("resolved", ("resolv", "closed")),
    ("open", ("ongoing", "under investigation")), ("final", ("effective", "in force")),
    ("draft", ("draft", "for comment")),
]


def _norm(text):
    return " ".join(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def _code(text):
    return re.sub(r"[^a-z0-9]", "", str(text or "").lower())


def _frame(frame):
    frame = re.sub(r"\.py::", ".", str(frame).strip().lower())
    return re.sub(r":\d+$", "", frame.replace("/", ".").replace("::", "."))


def _series(version):
    match = re.search(r"(\d+)\.(\d+)", str(version))
    return "%s.%s" % match.groups() if match else _norm(version)


def _doi(doi):
    doi = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", str(doi or "").strip().lower())
    return re.sub(r"^doi:\s*", "", doi).rstrip(". ")


def _author(name):
    name = str(name).strip()
    if "," in name:
        surname, given = [p.strip() for p in name.split(",", 1)]
    else:
        parts = name.split()
        surname, given = (parts[-1], " ".join(parts[:-1])) if len(parts) > 1 else (name, "")
    return _norm(surname), _norm(given)[:1]


def _status_class(text):
    text = _norm(text)
    return next((cls for cls, stems in _STATUS_STEMS if any(s in text for s in stems)), "none")


class Schema:
    """How one dataset's records are read: text to MinHash, decisive fields, answer."""

    def __init__(self, name, text, key, answer):
        self.name, self.text, self.key, self.answer = name, text, key, answer


def _venue_map(env_dir):
    """Venue name or abbreviation -> canonical abbreviation, from db.json when present."""
    path = os.path.join(env_dir, "db.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as handle:
        venues = json.load(handle).get("venues", [])
    table = {}
    for venue in venues:
        canonical = _norm(venue["abbrev"][0] if venue.get("abbrev") else venue["name"])
        for alias in [venue["name"]] + list(venue.get("abbrev", [])):
            table[_norm(alias)] = canonical
    return table


def detect_schema(record, env_dir):
    """Pick the schema from the fields a history record carries."""
    if "error_code" in record:
        return Schema("tickets", lambda r: r["subject"] + "\n" + r["body"],
                      lambda r: (_norm(r["product"]), _code(r["error_code"]), _norm(r["platform"])),
                      lambda r: {"resolution_id": r["resolution_id"]})
    if "top_frame" in record:
        return Schema("bugs", lambda r: "\n".join((r["title"], r["body"], r["stacktrace"])),
                      lambda r: (str(r["exception"]).split(".")[-1].lower(), _frame(r["top_frame"]),
                                 _series(r["version"])),
                      lambda r: {"component": r["component"], "root_cause": r["root_cause"]})
    if "citation" in record:
        venues = _venue_map(env_dir)

        def key(r):
            c = r["citation"]
            return (_doi(c.get("doi")), _norm(c.get("title")), tuple(_author(a) for a in c.get("authors", [])),
                    venues.get(_norm(c.get("venue")), _norm(c.get("venue"))), str(c.get("year")))
        return Schema("citations", lambda r: r["raw"], key, lambda r: dict(r["verdict"]))
    if "scenario" in record and "kind" in record:
        return Schema("corpus", lambda r: r["subject"] + "\n" + r["body"],
                      lambda r: (_code(r["scenario"]), _norm(r["kind"]), _norm(r.get("target"))),
                      lambda r: dict(r["answer"]))
    if "category" in record and "title" in record:
        def key(r):
            ident = _IDENT.search(r["title"])
            return (ident.group(0).upper() if ident else None, _status_class(r["title"] + " " + r["body"]))
        return Schema("docs", lambda r: r["title"] + "\n" + r["body"], key,
                      lambda r: {"category": r["category"], "duplicate_of": r["hid"]})
    raise ValueError("unrecognised record layout: %s" % sorted(record))


def _same_answer(a, b):
    return json.dumps(a, sort_keys=True).lower() == json.dumps(b, sort_keys=True).lower()


class ReusePolicy:
    """MinHash index of verified records plus the validate-then-threshold decision."""

    def __init__(self, env_dir, threshold=None, margin=MARGIN, floor=FLOOR, bands=BANDS):
        with open(os.path.join(env_dir, "history.jsonl"), encoding="utf-8") as handle:
            history = [json.loads(line) for line in handle if line.strip()]
        self.schema = detect_schema(history[0], env_dir)
        self.hasher = MinHasher()
        self.index = LSHIndex(bands=bands)
        self.margin = margin
        for record in history:
            self._add(record["hid"], record, self.schema.answer(record))
        self.calibrated = self._calibrate(floor)
        self.threshold = self.calibrated if threshold is None else threshold

    def _add(self, key, record, answer):
        sig = self.hasher.signature_of_text(self.schema.text(record))
        self.index.add(key, sig, {"key": self.schema.key(record), "answer": answer})

    def _calibrate(self, floor):
        """Highest similarity of two history records with equal fields but different answers, plus margin."""
        groups = {}
        for rid, payload in self.index.payloads.items():
            groups.setdefault(payload["key"], []).append(rid)
        worst = 0.0
        for ids in groups.values():
            for i, a in enumerate(ids):
                for b in ids[i + 1:]:
                    pa, pb = self.index.payloads[a], self.index.payloads[b]
                    if not _same_answer(pa["answer"], pb["answer"]):
                        sa, sb = self.index.signatures[a], self.index.signatures[b]
                        worst = max(worst, sum(x == y for x, y in zip(sa, sb)) / len(sa))
        self.conflict_max = worst
        return max(floor, worst + self.margin) if worst else floor

    def lookup(self, task):
        """Return a decision dict; `answer` is None when the agent must run."""
        start = time.perf_counter()
        sig = self.hasher.signature_of_text(self.schema.text(task))
        key = self.schema.key(task)
        hits = self.index.query(sig)
        valid = [(s, k) for s, k in hits if self.index.payloads[k]["key"] == key]
        decision = {"answer": None, "match": None, "similarity": hits[0][0] if hits else 0.0,
                    "candidates": len(hits), "valid": len(valid), "reason": "no candidate"}
        if hits and not valid:
            decision["reason"] = "fields differ"
        elif valid:
            best_sim, best = valid[0]
            answer = self.index.payloads[best]["answer"]
            rivals = [s for s, k in valid if not _same_answer(self.index.payloads[k]["answer"], answer)]
            decision.update(similarity=best_sim, match=best)
            if best_sim < self.threshold:
                decision["reason"] = "below threshold"
            elif rivals and max(rivals) >= best_sim - self.margin:
                decision["reason"] = "conflicting matches"
            else:
                decision.update(answer=dict(answer), reason="reuse")
        decision["seconds"] = time.perf_counter() - start
        return decision

    def add(self, task, answer):
        """Index a task whose answer passed verification, so later duplicates can reuse it."""
        self._add(task["tid"], task, dict(answer))
