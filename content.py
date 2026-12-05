"""Content-level reuse: fold tool output that repeats output the agent has already seen.

A tool result is first cut into segments: a whole file for read_file, and one segment
per file for multi-file output (grep's 'path:line: text' lines, or bash output with
'=== path ===' / '==> path <==' headers). A result that cannot be cut is one segment.

Detection is MinHash. Every segment shown in full is indexed by the signature of its
3-shingles over tokens with numbers masked, so two host snapshots that differ only in
uptime and disk usage look alike. LSH proposes earlier segments above `threshold`.

Rendering is an exact line diff (difflib) against the proposed source, on the raw text.
Every line that is new, changed or missing is printed verbatim, numbers included, so the
segment can be rebuilt exactly from the source plus the fold and nothing answer-critical
is summarised away. A segment is folded only when the fold is at least `min_saving`
shorter than the segment; otherwise it is shown as is and becomes a source itself.

When nothing folds, a last pass looks at quoted runs (consecutive lines starting with
'>'). A run whose unquoted text is an exact copy of lines already shown, as when a reply
quotes the message before it, becomes a one-line reference.

Only text shown verbatim becomes a source, so a fold never points at another fold.
"""

import difflib
import re
import time

from minhash import LSHIndex, MinHasher, shingles

THRESHOLD = 0.5     # masked-token Jaccard needed before a diff is attempted
MIN_SAVING = 0.30   # a fold must remove at least this share of a segment's characters
MIN_CHARS = 300     # shorter segments are shown untouched
MIN_QUOTE = 200     # characters in a quoted run before it is worth folding
FOLDED_TOOLS = ("read_file", "bash", "grep")

_LINE_NO = re.compile(r"^\d+\t")
_QUOTE = re.compile(r"^> ?")
_PREFIXED = re.compile(r"^([\w.\-/]+\.\w+)(?=[:-]\d*[:-]?)")
_HEADER = re.compile(r"^(?:=+>?|-{3,}|#{2,})\s*([\w.\-/]+\.\w+)\s*(?:<?=*|-*|#*)\s*$")


def _label(tool, args):
    if tool == "read_file":
        return "read_file %s" % args.get("path", "?")
    if tool == "bash":
        command = " ".join(str(args.get("command", "")).split())
        return "bash `%s`" % (command[:60] + ("..." if len(command) > 60 else ""))
    return "%s %s" % (tool, " ".join("%s=%s" % kv for kv in sorted(args.items())))


def segment(tool, text):
    """[(name, prefix, lines)] whose concatenation (prefix + line) is the result's text.

    read_file loses its 'N<TAB>' numbering here; the fold reports line numbers instead.
    """
    lines = text.split("\n")
    if tool == "read_file":
        if all(_LINE_NO.match(l) for l in lines if l):
            lines = [_LINE_NO.sub("", l, count=1) for l in lines]
        return [(None, "", lines)]
    paths = [_PREFIXED.match(l) for l in lines]
    if paths and paths[0] and all(m or l == "--" for m, l in zip(paths, lines)):
        segments = []                                # grep-style: one segment per path
        for line, match in zip(lines, paths):
            if match and (not segments or segments[-1][0] != match.group(1)):
                segments.append((match.group(1), match.group(1), []))
            segments[-1][2].append(line[len(match.group(1)):] if match else line)
        return segments
    segments = [(None, "", [])]
    for line in lines:                               # '=== path ===' headers start a segment
        match = _HEADER.match(line)
        if match:
            segments.append((match.group(1), "", []))
        segments[-1][2].append(line)
    return [s for s in segments if s[2]]


def render_diff(old, new, source, name, prefix):
    """`new` as `old` plus every non-identical line, numbered within this segment."""
    changes = [op for op in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes()
               if op[0] != "equal"]
    what = "%s: %d lines" % (name, len(new))
    if prefix:
        what += " (each line except '--' begins with '%s', omitted below)" % prefix
    if not changes:
        return "[reuse] %s, identical to %s." % (what, source)
    out = ["[reuse] %s, identical to %s except as listed. '+ N:' is line N of this part; "
           "'- ' is a line of %s absent here." % (what, source, source)]
    for tag, i1, i2, j1, j2 in changes:
        if tag == "insert":
            out.append("@@ new lines %d-%d" % (j1 + 1, j2))
        elif tag == "delete":
            out.append("@@ after line %d, its lines %d-%d are absent" % (j1, i1 + 1, i2))
            out += ["- %s" % line for line in old[i1:i2]]
        else:
            out.append("@@ lines %d-%d replace its lines %d-%d" % (j1 + 1, j2, i1 + 1, i2))
        out += ["+ %d: %s" % (j1 + k + 1, line) for k, line in enumerate(new[j1:j2])]
    return "\n".join(out)


class ContentReuse:
    """One per agent trajectory: remembers what was shown and folds what repeats."""

    def __init__(self, threshold=THRESHOLD, min_saving=MIN_SAVING, min_chars=MIN_CHARS):
        self.threshold, self.min_saving, self.min_chars = threshold, min_saving, min_chars
        self.hasher = MinHasher()
        self.index = LSHIndex(bands=32)
        self.sources = []       # (label, lines) of every segment shown in full
        self.stats = {"calls": 0, "folded": 0, "quote_folds": 0,
                      "chars_in": 0, "chars_out": 0, "seconds": 0.0}

    def process(self, tool, args, output):
        """Return the text the model should see for this tool result."""
        start = time.perf_counter()
        text = str(output)
        result = text
        if tool in FOLDED_TOOLS and len(text) >= self.min_chars and not text.startswith("ERROR"):
            result = self._fold(tool, args, text)
        self.stats["calls"] += 1
        self.stats["chars_in"] += len(text)
        self.stats["chars_out"] += len(result)
        self.stats["seconds"] += time.perf_counter() - start
        return result

    def _fold(self, tool, args, text):
        label = _label(tool, args)
        parts, folds = [], 0
        for name, prefix, lines in segment(tool, text):
            body = "\n".join(l if l == "--" else prefix + l for l in lines)
            sig = self.hasher.signature(shingles("\n".join(lines), mask_numbers=True))
            folded = None
            if len(body) >= self.min_chars:
                title = "%s in %s" % (name, label) if name else label
                for _, key in self.index.query(sig, self.threshold):
                    source, source_lines = self.sources[key]
                    candidate = render_diff(source_lines, lines, "the earlier " + source, title, prefix)
                    if folded is None or len(candidate) < len(folded):
                        folded = candidate
            if folded is not None and len(folded) <= (1 - self.min_saving) * len(body):
                parts.append(folded + "\n[end reuse]")
                folds += 1
            else:
                parts.append(body)
                self.index.add(len(self.sources), sig)
                self.sources.append((("%s in %s" % (name, label)) if name else label, lines))
        if folds:
            self.stats["folded"] += folds
            result = "\n".join(parts)
            return result[:-len("\n[end reuse]")] if result.endswith("\n[end reuse]") else result
        quoted = self._fold_quotes(text.split("\n"), label)
        if quoted is not None and len(quoted) <= (1 - self.min_saving) * len(text):
            self.stats["quote_folds"] += 1
            return quoted
        return text

    def _find(self, run):
        """'label lines a-b' of an earlier segment containing `run` contiguously, or None."""
        for label, lines in self.sources:
            for i in range(len(lines) - len(run) + 1):
                if lines[i] == run[0] and lines[i:i + len(run)] == run:
                    return "the earlier %s, lines %d-%d" % (label, i + 1, i + len(run))
        return None

    def _fold_quotes(self, lines, label):
        """Replace each quoted run that repeats earlier text exactly by a reference to it."""
        plain = [_LINE_NO.sub("", l, count=1) for l in lines]
        out, i, folded = [], 0, False
        while i < len(lines):
            j = i
            while j < len(lines) and plain[j].startswith(">"):
                j += 1
            run = [_QUOTE.sub("", l, count=1) for l in plain[i:j]]
            ref = self._find(run) if sum(map(len, run)) >= MIN_QUOTE else None
            if ref:
                out.append("[reuse] the %d quoted lines here are %s, each prefixed '> '." % (j - i, ref))
                folded = True
            else:
                out += lines[i:max(j, i + 1)]
            i = max(j, i + 1)
        if not folded:
            return None
        return "[reuse] %s: quoted repeats folded, every other line verbatim.\n%s" % (label, "\n".join(out))


def wrap_tools(tools, layer):
    """Copies of the Spartacus read_file, bash and grep tools whose results pass through `layer`."""
    from spartacus.tools import Tool

    wrapped = []
    for item in tools:
        if item.name in FOLDED_TOOLS:
            def run(_item=item, **kwargs):
                return layer.process(_item.name, kwargs, _item.run(**kwargs))
            wrapped.append(Tool(item.name, item.spec, run))
    return wrapped
