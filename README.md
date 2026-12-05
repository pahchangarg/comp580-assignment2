# MinHash for Efficient Agent Trajectories (COMP 480/580, Assignment 2)

MinHash-based task-level and content-level reuse for the Spartacus agent, evaluated on the
assignment's datasets with `gemini-3.5-flash-lite`. The report, with results, plots and the
answers to the discussion questions, is in [`report/REPORT.md`](report/REPORT.md). The original
assignment description is in [`ASSIGNMENT.md`](ASSIGNMENT.md).

## Implementation

| File | What it does |
|---|---|
| `minhash.py` | 3-word shingles, 128-function MinHash signatures, banded LSH index |
| `policy.py` | Task-level reuse: LSH retrieval, field validation, per-dataset threshold calibrated from history |
| `content.py` | Content-level reuse: folds near-duplicate tool output into an exact line diff against what was already shown |

Experiment scripts:

| File | What it does |
|---|---|
| `run_experiments.py` | Runs the unmodified Spartacus harness on each task under the four configurations and verifies every answer |
| `sweep.py` | Offline threshold sweep for the task policy (no model calls) |
| `check_content.py` | Offline content-layer savings and exact-rebuild check (no model calls) |
| `analyze.py` | Tables and figures from `results/` |

The datasets, verifiers and harness are used unchanged.

## Reproducing

```sh
git clone https://github.com/sahiljoshi515/Spartacus ../Spartacus   # or set SPARTACUS_HOME
python3 -m pip install -r requirements.txt
mkdir -p ~/.config/spartacus && echo "GEMINI_API_KEY=<key>" > ~/.config/spartacus/env

python3 run_experiments.py --limit 20 --workers 8
python3 sweep.py
python3 check_content.py
python3 analyze.py --limit 20
```

`run_experiments.py --help` lists the options (datasets, configurations, threshold override,
token budget). Results are appended to `results/<config>/<dataset>.jsonl`, and a rerun resumes
where the previous one stopped.
