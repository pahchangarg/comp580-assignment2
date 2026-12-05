"""Offline threshold sweep for task-level reuse (no model calls).

    python3 sweep.py --out results/sweep.json

For each dataset and threshold the incoming stream is replayed through ReusePolicy.
A task that is not reused is assumed to be solved correctly by the agent and is then
indexed with its verified answer, which is what the runner does after a PASS; the
labels stand in for that agent answer here and are used for nothing else. Each reuse is
graded by the dataset's verifier. The sweep runs twice: with the field validation
and with it switched off, to show what similarity alone would reuse.
"""

import argparse
import json
import os

import policy
from run_experiments import DATASETS, load_tasks, load_verifier

ALL = ["tickets", "bugs", "docs", "citations", "hosts", "configs", "code", "threads", "revisions", "logs"]
THRESHOLDS = [round(0.1 * i, 1) for i in range(1, 11)]


def replay(name, threshold, validate):
    env = os.path.join(DATASETS, name, "env")
    verifier = load_verifier(name)
    with open(os.path.join(DATASETS, name, "hidden", "labels.json"), encoding="utf-8") as handle:
        labels = json.load(handle)
    reuse = policy.ReusePolicy(env, threshold=threshold)
    if not validate:
        reuse.schema.key = lambda record: None
        for payload in reuse.index.payloads.values():
            payload["key"] = None
    tasks = load_tasks(env)
    duplicates = sum(1 for t in tasks if labels[t["tid"]]["dup_of"])
    reused = wrong = 0
    for task in tasks:
        decision = reuse.lookup(task)
        if decision["answer"] is not None:
            reused += 1
            wrong += bool(verifier.shortfall(task["tid"], decision["answer"]))
        else:
            reuse.add(task, labels[task["tid"]]["answer"])
    return {"tasks": len(tasks), "duplicates": duplicates, "reused": reused, "wrong": wrong,
            "calibrated": reuse.calibrated}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--datasets", nargs="+", default=ALL)
    parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "sweep.json"))
    args = parser.parse_args()
    rows = []
    for name in args.datasets:
        for validate in (True, False):
            for threshold in THRESHOLDS + [None]:
                row = replay(name, threshold, validate)
                row.update(dataset=name, validate=validate, threshold=threshold)
                rows.append(row)
                print("%-10s validate=%-5s thr=%-5s reused=%2d/%2d dup  wrong=%d" % (
                    name, validate, "cal" if threshold is None else threshold, row["reused"],
                    row["duplicates"], row["wrong"]))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=1)


if __name__ == "__main__":
    main()
