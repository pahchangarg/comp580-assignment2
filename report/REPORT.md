# COMP 480/580 Assignment 2: MinHash for Efficient Agent Trajectories

## 1. Summary

I implemented MinHash with LSH (`minhash.py`), a task-level reuse policy (`policy.py`) and a
content-level reuse layer (`content.py`), and evaluated them with the unmodified Spartacus harness
and `gemini-3.5-flash-lite` on 8 datasets: **tickets, docs, hosts, configs, code, threads,
revisions, logs**. The same first 20 tasks of each stream (160 tasks) were run under all four
configurations.

| Config | Accuracy | Reused | Tool calls | Model requests | Input tokens | Total time (s) | MinHash overhead (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 96.9% | 0 | 1834 | 1994 | 13,264,506 | 2395 | 0.00 |
| Task reuse | 96.9% | 58 | 1168 | 1269 | 6,800,633 (-49%) | 1280 | 0.21 |
| Content reuse | 95.0% | 0 | 1759 | 1912 | 10,883,215 (-18%) | 1585 | 7.26 |
| Both | 95.0% | 59 | 1190 | 1291 | 7,727,011 (-42%) | 910 | 4.69 |

Task-level reuse answered 58 of 160 tasks without running the agent, with **zero incorrect
reuses**, and cut input tokens by about half and tool calls by a third at unchanged accuracy.
Content-level reuse is exact (every fold rebuilds the original output, verified offline) and
cheap (6 ms per tool call), but in live runs it removed only 5.6% of tool-output text, because
the agent mostly asks narrow questions (`grep`) rather than reading whole near-duplicate files.

## 2. Methodology

### 2.1 MinHash and LSH (`minhash.py`)

* **Shingles.** Text is lower-cased and split into alphanumeric tokens; a shingle is three
  consecutive tokens. An optional mode replaces every number (and hex id) by `0`; it is used only
  by the content layer, never for task identity.
* **Signatures.** Each shingle is hashed once to 64 bits with BLAKE2b. The 128 hash functions are
  universal hashes `h_i(x) = (a_i x + b_i) mod p` with `p = 2^61 - 1` and `(a_i, b_i)` drawn from a
  fixed seed (580). A signature keeps the minimum of each `h_i` over the set, and the estimated
  Jaccard similarity is the fraction of equal components. On 3,000 random ticket pairs the estimate
  has mean error 0.001 and RMSE 0.019; a signature costs about 1.3 ms for a 70-shingle record.
* **LSH.** The signature is split into `b` bands of `r` rows; two items are candidates if any band
  matches exactly, with probability `1 - (1 - J^r)^b`. Task reuse uses 64 bands of 2 rows (a pair at J = 0.2 is
  found with probability 0.93) because paraphrased duplicates have low lexical overlap; content
  reuse uses 32 bands of 4 rows (J = 0.5 found with probability 0.87) because only close copies are worth
  diffing.

### 2.2 Task-level reuse policy (`policy.py`)

An incoming task is answered from an earlier verified record only if it passes three gates:

1. **Retrieval.** The task text (subject + body, title + body + stack trace, or the raw citation,
   depending on the dataset) is MinHashed and looked up in the LSH index of all verified records.
2. **Field validation.** The candidate must agree with the task on the dataset's decisive visible
   fields after normalisation, as each `INSTRUCTIONS.md` specifies: product, error code and
   platform (tickets); exception, top frame and version series (bugs); identifier and status class
   (docs); all five normalised citation fields (citations); scenario, kind and target (corpus
   datasets). The schema is detected from the record fields, so the policy needs no dataset name.
3. **A per-dataset similarity threshold, calibrated from the visible history only.** Among history
   records that share the decisive fields but carry different verified answers, the policy takes
   the highest estimated similarity and adds a margin of 0.10 (about two standard deviations of a
   128-hash estimate). Where no such pair exists, the fields alone identify the item and the
   threshold falls to a floor of 0.20 that only filters LSH noise. This gave τ = 0.67 for tickets
   (its history holds same-field twins with a different cue at J ≈ 0.57), τ = 0.38 for bugs, and
   τ = 0.20 for the others. No hidden label is used.

Finally the valid candidates above τ must agree on one answer, and no valid candidate with a
different answer may lie within the margin of the best one; otherwise the agent runs. For docs, a
reused history answer sets `duplicate_of` to the matched record's `hid`. A newly solved task is
added to the index only after the verifier passed it (the runner calls `policy.add` only then).

### 2.3 Content-level reuse (`content.py`)

The layer wraps the harness's `read_file`, `bash` and `grep` tools (passed as `extra_tools`, which
override the built-ins by name, so the harness is not modified). For each tool result:

1. **Segmentation.** A file read is one segment. Multi-file output is cut into one segment per
   file: `path:line: text` lines (grep) or `=== path ===` / `==> path <==` headers (bash loops).
2. **Detection.** Each segment's MinHash over number-masked tokens is queried against every
   segment shown earlier in the trajectory (including earlier segments of the same result).
3. **Exact rendering.** For each candidate above 0.5, a `difflib` line diff on the raw, unmasked
   text is rendered: a header naming the source, then every new or changed line verbatim with its
   line number, and every missing line verbatim. Masking is only used to *find* a source; numbers,
   identifiers and configuration values are always printed as they are.
4. **Safety and savings.** The shortest rendering is used only if it is at least 30% shorter than
   the segment; otherwise the segment is shown unchanged and becomes a source itself. Folds never
   point at other folds. If nothing folds, quoted e-mail runs (`> ` lines) that exactly repeat
   lines already shown become a one-line reference.

Example (hosts, the second snapshot read in a task, from 2,557 to 1,200 characters):

```
[reuse] read_file inventory/worker-02.txt: 97 lines, identical to the earlier read_file
inventory/worker-01.txt except as listed. ...
@@ lines 5-5 replace its lines 5-5
+ 5: hostname = worker-02
@@ lines 14-15 replace its lines 14-15
+ 14: memory_free_mb = 13326
+ 15: uptime_days = 23
@@ lines 56-56 replace its lines 56-56
+ 56: coreutils = 9.4-3ubuntu6
@@ lines 62-67 replace its lines 62-67
+ 62: /  /dev/nvme0n1p2  ext4  size_gb=80  used_pct=87
...
```

The planted package drift (`coreutils`) and every disk percentage stay visible. `check_content.py`
replays a fixed tool sequence on all 144 corpus scenarios and rebuilds every folded segment from
its source: **0 of 1,491 folds failed to rebuild exactly**.

| Dataset (offline replay) | Saving | Folds |
|---|---:|---:|
| code | 52.8% | 340 |
| revisions | 43.1% | 388 |
| configs | 40.7% | 316 |
| hosts | 37.7% | 199 |
| threads | 13.7% | 248 |
| logs | 0.0% | 0 |

### 2.4 Experimental setup

* Model `gemini-3.5-flash-lite`, the harness's default sampling settings, `max_turns = 30`,
  sub-agents disabled, the same fixed prompt in every configuration.
* Each task runs in a fresh directory containing `INSTRUCTIONS.md`, `history.jsonl`,
  `task.json`, any reference file (`db.json`) and, for corpus datasets, the task's scenario files.
  `hidden/` is never copied.
* Tasks are processed in stream order (`seq`). Input tokens, output tokens and model requests come
  from the API's usage metadata; tool calls are counted from the harness's events; time is wall
  clock per task including MinHash lookup and content processing (verification excluded).
* The budget allowed one run per configuration on the first 20 tasks of each of 8 datasets. The
  offline sweep (`sweep.py`) and the content check (`check_content.py`) cover all tasks of all 10
  datasets and use no model calls.

## 3. Results

![Efficiency vs correctness](figures/tradeoff.png)

![Input tokens per dataset](figures/datasets.png)

| Dataset | Baseline | Task reuse | Content reuse | Both |
|---|---:|---:|---:|---:|
| code | 100% / 1530k / 233 | 100% / 982k / 169 | 100% / 980k / 207 | 100% / 763k / 167 |
| configs | 100% / 916k / 195 | 95% / 498k / 115 | 100% / 891k / 195 | 95% / 738k / 136 |
| docs | 90% / 3494k / 241 | 95% / 926k / 115 | 85% / 2215k / 233 | 90% / 1401k / 123 |
| hosts | 100% / 1048k / 184 | 100% / 467k / 110 | 95% / 901k / 170 | 100% / 371k / 115 |
| logs | 100% / 869k / 188 | 100% / 497k / 105 | 100% / 1145k / 208 | 100% / 915k / 129 |
| revisions | 90% / 2262k / 286 | 95% / 1478k / 236 | 95% / 1727k / 275 | 90% / 1551k / 201 |
| threads | 100% / 1486k / 270 | 100% / 893k / 162 | 100% / 1520k / 274 | 95% / 843k / 150 |
| tickets | 95% / 1659k / 237 | 90% / 1060k / 156 | 85% / 1504k / 197 | 90% / 1145k / 169 |

Cells are accuracy / input tokens / tool calls over 20 tasks.

**Reading the numbers.** Each configuration was run once, and the agent is not deterministic: on
the baseline used anywhere from 17k to 636k input tokens per task (the largest was one docs task
with 26 model requests), and a single task is 5 percentage points of a dataset's accuracy. Accuracy
differences of one or two tasks between configurations are within this noise. Wall time also
depends on API latency, which differed between sessions (1.2 s per model request in the baseline
run against 0.7 to 1.0 s in the others), so time savings are better read from the avoided agent runs:
task reuse skipped 58 runs, and the median agent run took 7.6 to 8.5 s in every configuration.

**Task reuse.** 58 reuses, 0 wrong. Every remaining failure was an agent error on a task the
agent actually ran (for example, copying a history answer that belonged to a different `kind`).
Reuse ranged from 4 of 20 (tickets, where τ = 0.67 rejects paraphrases, and revisions) to 10 of 20
(docs).

**Content reuse.** Live runs folded 185 segments and removed 5.6% of tool-output characters
(code 20%, revisions 12%, logs 10%, configs/hosts/tickets/docs ≤ 2%). The larger drop in total
input tokens (-18%) is mostly run-to-run variance in how many turns the agent took, not folding.
Of the 8 failures in the content-only configuration, 7 occurred in trajectories with no fold at
all; the eighth was a revisions `introduced_in` question. In the combined configuration 5 of 8
failures involved at least one fold (two revisions, one configs, one threads count, one tickets).
`introduced_in` is hard for the agent in general: both baseline failures on revisions are also
`introduced_in` questions (see Q6).

![Overhead vs savings](figures/overhead.png)

**Overhead.** A task lookup takes 1.3 ms on average (3.2 ms worst), 0.21 s for all 160 tasks. The
content layer costs 5.8 ms per tool call, 7.3 s across 160 trajectories. Both are three to four
orders of magnitude below the time of one model request.

### Threshold sweep (offline, all tasks, all 10 datasets)

![Impact of similarity threshold](figures/threshold.png)

`sweep.py` replays each full stream through the policy; a task that is not reused is assumed to
be solved and is indexed with its verified answer, as the runner does after a pass.

| Dataset | Calibrated τ | Duplicates | Correct reuses | Wrong reuses | Wrong at τ=0.5, no field check | Wrong at τ=0.5, with field check |
|---|---:|---:|---:|---:|---:|---:|
| tickets | 0.67 | 28 | 19 | 0 | 14 | 8 |
| bugs | 0.38 | 24 | 22 | 0 | 9 | 0 |
| docs | 0.20 | 24 | 24 | 0 | 10 | 0 |
| citations | 0.20 | 28 | 26 | 0 | 16 | 0 |
| hosts | 0.20 | 16 | 14 | 0 | 11 | 0 |
| configs | 0.20 | 16 | 15 | 0 | 12 | 0 |
| code | 0.20 | 16 | 13 | 0 | 13 | 0 |
| threads | 0.20 | 16 | 14 | 0 | 11 | 0 |
| revisions | 0.20 | 16 | 13 | 0 | 10 | 0 |
| logs | 0.20 | 16 | 13 | 0 | 10 | 0 |

## 4. Discussion

**Q1. When is task reuse beneficial?** When the stream really repeats items and the answer is a
function of the item alone, so a verified answer stays correct. Record datasets with a sufficient
visible key (docs, citations, bugs) and every corpus dataset (where `scenario`, `kind` and
`target` determine the answer) are the best fit: once a candidate passes the field check, reuse is
safe at a low threshold and recovers 13 to 26 duplicates per stream offline. A duplicate eliminates
agent execution entirely when it matches an already verified record, so the answer is copied and
no model call, tool call or file read happens. In the live runs this happened for 58 of 160 tasks
and removed 36% of tool calls and 49% of input tokens. It is least useful where identity depends on
free text the fields do not capture (tickets), because the threshold must then stay high.

**Q2. Is high similarity sufficient?** No. In docs, `T-0d3373` is the same change memo as
history record `H-c4e1e0` with the status word flipped from *approved* to *rejected*; its
estimated Jaccard is 0.91, higher than many genuine duplicates (edits sit at 0.67 to 0.84 and
paraphrases at 0.27 to 0.37). Similarity alone at τ = 0.5 makes 10 wrong reuses on docs and 14 on
tickets. The policy rejects the docs case at the field gate: the status class (`rejected` vs
`approved`) differs. Tickets have a harder case the fields cannot see: `T-c24ed9` and its history
twin share product, code (E-4133) and platform, and differ only in the two cue sentences (a
password reset vs a wrong clock), giving answers R-02 and R-12 at J ≈ 0.48. Here the calibrated
threshold does the work: the history contains such twins up to J = 0.57, so τ = 0.67 keeps all
cue flips out while still accepting exact, formatted and reordered duplicates.

**Q3. How does the threshold affect performance?** Lowering τ finds more duplicates
(paraphrases sit at J ≈ 0.2 to 0.4) but, without validation, quickly admits hard negatives: with no
field check, every dataset has 9 to 16 wrong reuses at τ = 0.5. With field validation the tradeoff
disappears for datasets whose fields are sufficient (0 wrong reuses at every τ from 0.1 up), and
the only cost of a high τ is lost recall. Tickets is the exception: with validation it still makes
8 wrong reuses at τ = 0.5 and none from 0.6 up. A single threshold is therefore not appropriate.
0.2 is right for docs or hosts and wrong for tickets, and 0.67 is safe for tickets but would give
up most paraphrased duplicates elsewhere. Calibrating per dataset from same-field, different-answer
pairs in the history gives the right value automatically and needs no labels.

**Q4. When is content-level reuse effective?** When the agent reads several near-identical
files whose exact differences are short. Code adapters (one template copied per provider) save
53% offline and 20% of tool output live; configs, revisions and hosts save 38 to 43% offline. Logs
are the counterexample: two hosts' logs are near-identical *up to numbers* (masked J ≈ 0.96 to 1.00),
so MinHash proposes a fold, but every line has a different timestamp or request id, the exact diff
is as long as the file, and the layer declines. A masked diff would have been shorter but would
hide the drifted `pool_size=32`, which is why the layer never uses one. Threads benefit little
(14%) because the repeated text is short quoted bodies and fourteen-line reports. Live savings
were much smaller than offline ones on hosts and configs (about 1 to 6%), because flash-lite usually
answers with one targeted `grep` over all files, which returns only a few lines per host.

**Q5. Which optimization is more valuable?** Task reuse, by a wide margin, in this setup. It
gave the largest token reduction (-49%), cut tool calls (-36%) and model requests (-36%), and
saved whole runs of about 8 s each, with no loss of accuracy and zero wrong reuses. Content reuse
cannot remove a run, only shorten tool results inside it, and saved 5.6% of tool-output text at no
measurable correctness benefit. I would prefer task reuse whenever requests repeat and their
identity can be validated from visible fields. I would prefer content reuse for one-off tasks over
large, repetitive corpora that the agent must read in full (many configuration copies, document
versions, generated code), and as a complement once task reuse has removed the repeats. Combining
both gave -42% tokens, slightly less than task reuse alone, within the run-to-run noise.

**Q6. Limitations and one improvement.** Lexical similarity misses equivalence that is not lexical:
paraphrased duplicates of tickets at J ≈ 0.2 to 0.35 are indistinguishable by shingles from
unrelated tickets, so recall there is 19 of 28. It also over-reads it: one changed word can flip
the answer while barely moving J (docs at 0.91). MinHash therefore needs a validator, and where
the decisive fact lives only in prose (the ticket cue), the threshold has to give up recall. On the
content side, a fold is diffed against the *most similar* earlier file, not the previous version;
on revisions this can make "in which version did this value first appear" harder, since the agent
must chain diffs. Two of the three fold-involved revisions failures were such questions, although
the baseline failed two of them as well, so one run cannot separate the two causes. Overhead
is negligible here (milliseconds against seconds per request), but it is not free for very small
tasks: a fold attempt costs a signature and a diff even when it is declined, as it always is on
logs. **Improvement:** keep MinHash for retrieval but replace the lexical validator on free text
with a structured check of the decisive slot, for example extracting the ticket's cue phrase with
the published cue vocabulary and requiring it to match. This would let the tickets threshold drop
to the floor and recover the paraphrased duplicates. For content, folding revisions against the
immediately preceding version (when it is a candidate) would keep a readable chain of changes.

## 5. Reproducing the experiments

```sh
git clone <this repository> Assignment2 && cd Assignment2
git clone https://github.com/sahiljoshi515/Spartacus ../Spartacus   # or set SPARTACUS_HOME
python3 -m pip install matplotlib
mkdir -p ~/.config/spartacus && echo "GEMINI_API_KEY=<key>" > ~/.config/spartacus/env

python3 run_experiments.py --limit 20 --workers 8   # 4 configs x 8 datasets, results/<config>/<dataset>.jsonl
python3 sweep.py                                    # offline threshold sweep, results/sweep.json
python3 check_content.py                            # offline fold savings and exact-rebuild check
python3 analyze.py --limit 20                       # tables (results/summary.md) and report/figures/
```

All randomness is seeded: the MinHash parameters use seed 580 and the datasets are the provided
builds. The model's own sampling is not seeded, so a rerun reproduces the policy decisions and fold
behaviour exactly but the agent's trajectories only approximately. The run results used in this
report are included in `results/`.
