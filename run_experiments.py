"""Run the Spartacus agent on the incoming tasks under the four reuse configurations.

    python3 run_experiments.py --datasets tickets docs hosts --configs baseline task content both

Each (dataset, configuration) pair processes its tasks in stream order (`seq`), one fresh
working directory per task holding INSTRUCTIONS.md, history.jsonl, task.json, any
reference file (db.json) and, for corpus datasets, the files of the task's scenario.
The verifier grades every answer.json; in the task-reuse configurations an answer is
indexed for later reuse only after it passed. One JSON line per task is appended to
results/<config>/<dataset>.jsonl; a rerun retries tasks that an API error cut short (with task
reuse, from the first such task on, because the index depends on stream order).

The harness, datasets and verifiers are used unmodified. Spartacus is found through
SPARTACUS_HOME (default: ../Spartacus next to this repository).
"""

import argparse
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get("SPARTACUS_HOME", os.path.join(os.path.dirname(HERE), "Spartacus")))

from spartacus import Harness  # noqa: E402
from spartacus.tools import core_tools  # noqa: E402

import content  # noqa: E402
import policy  # noqa: E402

DATASETS = os.path.join(HERE, "assignment2", "datasets")
CONFIGS = {"baseline": (False, False), "task": (True, False), "content": (False, True), "both": (True, True)}
PROMPT = ("Solve the request in task.json by following INSTRUCTIONS.md in this directory. "
          "Write the answer to answer.json exactly as the instructions specify.")
_lock = threading.Lock()
_spent = {"input_tokens": 0}


def load_verifier(name):
    spec = importlib.util.spec_from_file_location("verify_" + name, os.path.join(DATASETS, name, "verify.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_tasks(env):
    folder = os.path.join(env, "incoming")
    tasks = []
    for name in sorted(os.listdir(folder)):
        with open(os.path.join(folder, name), encoding="utf-8") as handle:
            tasks.append(json.load(handle))
    return sorted(tasks, key=lambda t: t.get("seq", 0))


def build_workdir(env, task):
    """A fresh directory with what the agent may see for this one task."""
    work = tempfile.mkdtemp(prefix="a2-%s-" % task["tid"])
    for name in os.listdir(env):
        path = os.path.join(env, name)
        if os.path.isfile(path):
            shutil.copy(path, work)
    if "scenario" in task:
        wanted = re.sub(r"[^a-z0-9]", "", task["scenario"].lower())
        scenarios = os.path.join(env, "scenarios")
        for name in os.listdir(scenarios):
            if re.sub(r"[^a-z0-9]", "", name.lower()) == wanted:
                shutil.copytree(os.path.join(scenarios, name), work, dirs_exist_ok=True)
    with open(os.path.join(work, "task.json"), "w", encoding="utf-8") as handle:
        json.dump(task, handle, indent=2)
    return work


def run_agent(work, model, max_turns, use_content):
    """Run Spartacus once; return (answer or None, counters)."""
    counts = {"requests": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0, "trace": []}

    def on_event(kind, payload):
        if kind == "assistant":
            usage = payload.get("usage") or {}
            counts["requests"] += 1
            counts["input_tokens"] += usage.get("input", 0)
            counts["output_tokens"] += usage.get("output", 0)
        elif kind == "tool_start":
            counts["tool_calls"] += 1
            args = " ".join("%s=%s" % kv for kv in sorted(payload.get("args", {}).items()))
            counts["trace"].append("%s %s" % (payload.get("name"), args[:120]))

    layer = content.ContentReuse() if use_content else None
    extra = content.wrap_tools(core_tools(work), layer) if layer else None
    agent = Harness(work, model=model, extra_tools=extra, on_event=on_event, max_turns=max_turns,
                    persist=False, enable_subagents=False)
    try:
        agent.run(PROMPT)
    except Exception as error:  # a failed API call is a failed task, recorded with its reason
        counts["error"] = "%s: %s" % (type(error).__name__, error)
    if layer:
        counts["content"] = dict(layer.stats)
    try:
        with open(os.path.join(work, "answer.json"), encoding="utf-8") as handle:
            return json.load(handle), counts
    except (OSError, ValueError):
        return None, counts


def run_stream(name, config, args):
    """All tasks of one dataset under one configuration, in stream order."""
    use_task, use_content = CONFIGS[config]
    env = os.path.join(DATASETS, name, "env")
    verifier = load_verifier(name)
    out_path = os.path.join(args.out, config, name + ".jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = {}
    if os.path.exists(out_path):   # resume: keep finished tasks, retry those an API error cut short
        with open(out_path, encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle]
        if use_task:   # the index depends on stream order: resume from the first API error
            rows = rows[:next((i for i, row in enumerate(rows) if row.get("error")), len(rows))]
        done = {row["tid"]: row for row in rows if not row.get("error")}
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(row) + "\n" for row in done.values())
    reuse = policy.ReusePolicy(env, threshold=args.threshold) if use_task else None
    tasks = load_tasks(env)[:args.limit] if args.limit else load_tasks(env)
    for task in tasks:
        if task["tid"] in done:  # replay what the index learned from this task
            row = done[task["tid"]]
            if reuse and row["passed"] and not row["reused"]:
                reuse.add(task, row["answer"])
            continue
        if args.token_budget and _spent["input_tokens"] >= args.token_budget:
            print("token budget reached; stopping %s/%s" % (config, name), flush=True)
            return
        start = time.perf_counter()
        row = {"tid": task["tid"], "seq": task.get("seq"), "dataset": name, "config": config,
               "reused": False, "requests": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0}
        decision = reuse.lookup(task) if reuse else None
        if decision:
            row["policy"] = {k: decision[k] for k in ("reason", "similarity", "match", "candidates", "valid", "seconds")}
            row["threshold"] = reuse.threshold
        if decision and decision["answer"] is not None:
            answer = decision["answer"]
            row["reused"] = True
        else:
            work = build_workdir(env, task)
            try:
                answer, counts = run_agent(work, args.model, args.max_turns, use_content)
            finally:
                shutil.rmtree(work, ignore_errors=True)
            row.update(counts)
        row["seconds"] = time.perf_counter() - start
        failures = verifier.shortfall(task["tid"], answer)
        row["passed"] = not failures
        row["failures"] = failures
        row["answer"] = answer
        if reuse and row["passed"] and not row["reused"]:
            reuse.add(task, answer)   # indexed only after successful verification
        with _lock:
            _spent["input_tokens"] += row["input_tokens"]
            with open(out_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            print("%-9s %-10s %s %s%s  %5.1fs  tok=%d" % (config, name, task["tid"], "PASS" if row["passed"] else "FAIL",
                  " (reused)" if row["reused"] else "", row["seconds"], row["input_tokens"]), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--datasets", nargs="+", default=["tickets", "docs", "hosts", "configs", "code",
                                                            "threads", "revisions", "logs"])
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--threshold", type=float, default=None, help="override the calibrated threshold")
    parser.add_argument("--limit", type=int, default=None, help="first N tasks of each stream")
    parser.add_argument("--token-budget", type=int, default=None,
                        help="stop starting new agent runs once this many input tokens were used")
    parser.add_argument("--workers", type=int, default=8, help="streams run in parallel")
    parser.add_argument("--out", default=os.path.join(HERE, "results"))
    args = parser.parse_args(argv)
    jobs = [(name, config) for name in args.datasets for config in args.configs]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in [pool.submit(run_stream, name, config, args) for name, config in jobs]:
            future.result()


if __name__ == "__main__":
    main()
