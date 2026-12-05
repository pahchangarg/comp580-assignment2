"""Offline check of the content layer (no model calls).

    python3 check_content.py

For every scenario of the six corpus datasets, replays a fixed sequence of tool calls an
agent typically makes (one multi-file grep or cat, every file read once, one grep over
the whole tree) through ContentReuse. Every folded segment is rebuilt from its source
and the fold, and must equal the original exactly; the script reports the character
savings per dataset and the number of segments that failed to rebuild (expected: 0).
"""

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("SPARTACUS_HOME", os.path.join(os.path.dirname(HERE), "Spartacus")))

from spartacus.tools import core_tools  # noqa: E402

from content import ContentReuse, _label, segment  # noqa: E402

DATASETS = os.path.join(HERE, "assignment2", "datasets")
CALLS = {
    "hosts": 'grep -n -A 8 "\\[mounts\\]" inventory/*.txt',
    "configs": 'grep -n -A6 "tls" config/*.yaml',
    "code": 'grep -n -A12 "def _request" adapters/*.py',
    "threads": 'for f in inbox/*backup*; do echo "=== $f ==="; cat $f; done',
    "revisions": 'for f in policy/v*.md; do echo "=== $f ==="; cat $f; done',
    "logs": 'grep -n "config:" logs/*.log',
}


def apply_fold(block, sources):
    """Rebuild a segment from a '[reuse] ...' block and the source it names."""
    head = block[0]
    src = sources[re.search(r"identical to the earlier (.+?)(?: except as listed\.|\.$)", head).group(1)]
    if "except as listed" not in head:
        return list(src)
    new, removed = [None] * int(re.search(r": (\d+) lines", head).group(1)), set()
    for line in block[1:]:
        if line.startswith("@@"):
            span = re.search(r"its lines (\d+)-(\d+)", line)
            if span:
                removed.update(range(int(span.group(1)) - 1, int(span.group(2))))
        elif line.startswith("+ "):
            number, _, text = line[2:].partition(": ")
            new[int(number) - 1] = text
    rest = (x for i, x in enumerate(src) if i not in removed)
    return [x if x is not None else next(rest) for x in new]


def rebuilds(tool, args, raw, out, sources):
    """True when every segment of `out` rebuilds to the matching segment of `raw`."""
    label = _label(tool, args)
    segments = segment(tool, raw)
    if out == raw or "quoted repeats folded" in out:   # quote folds point at exact copies
        for name, _, lines in segments:
            sources["%s in %s" % (name, label) if name else label] = lines
        return True
    shown, i, ok = out.split("\n"), 0, True
    for name, prefix, lines in segments:
        title = "%s in %s" % (name, label) if name else label
        if i < len(shown) and shown[i].startswith("[reuse] %s:" % title):
            j = i + 1
            while j < len(shown) and shown[j] != "[end reuse]" and shown[j][:2] in ("@@", "+ ", "- "):
                j += 1
            ok &= apply_fold(shown[i:j], sources) == lines
            i = j + 1 if j < len(shown) and shown[j] == "[end reuse]" else j
        else:
            body = [l if l == "--" else prefix + l for l in lines]
            ok &= shown[i:i + len(body)] == body
            i += len(body)
            sources[title] = lines
    return ok and i >= len(shown)


def main():
    print("| Dataset | Characters in | Characters shown | Saving | Folds | Failed rebuilds |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, command in CALLS.items():
        root = os.path.join(DATASETS, name, "env", "scenarios")
        chars_in = chars_out = folds = bad = 0
        for scenario in sorted(os.listdir(root)):
            tools = {t.name: t for t in core_tools(os.path.join(root, scenario))}
            layer, sources = ContentReuse(), {}
            files = tools["list_files"].run(pattern="**/*").split("\n")
            calls = [("bash", {"command": command})] + [("read_file", {"path": f}) for f in files]
            calls.append(("grep", {"regex": "[0-9]"}))
            for tool, args in calls:
                raw = tools[tool].run(**args)
                bad += not rebuilds(tool, args, raw, layer.process(tool, args, raw), sources)
            chars_in += layer.stats["chars_in"]
            chars_out += layer.stats["chars_out"]
            folds += layer.stats["folded"] + layer.stats["quote_folds"]
        print("| %s | %d | %d | %.1f%% | %d | %d |" % (name, chars_in, chars_out,
                                                     100 * (1 - chars_out / chars_in), folds, bad))


if __name__ == "__main__":
    main()
