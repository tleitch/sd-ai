# Local LLM benchmarking — weekly pipeline

Runs newly released open-weight models through the sd-ai CLD, Discussion and SFD
leaderboards on the Mac Studio (M3 Ultra, 512 GB), continuing the study in
`private-notes/cld-benchmark-paper.tex` (main checkout). It sits on top of the
upstream `evals/run.js`; nothing here changes how tests are graded.

## Layout

| Path | What |
|---|---|
| `bench/profiles/*.json` | one file per model build: backend, weights, quant, context |
| `bench/queue.json` | what to run next, in order |
| `bench/sweep.js` | runs one profile: starts the server, generates the experiment, runs evals, summarises |
| `bench/queue.js` | works through the queue unattended, resumable |
| `bench/intake.js` | `add` downloads a model + writes its profile; `remove` deletes weights |
| `bench/report.js` | score table across runs, optionally with the published cloud leaderboard |
| `bench/judge.json`, `judge.js` | the local Discussion judge |
| `bench/regrade.js` | grades held-back Discussion runs with the judge |
| `bench/calibrate-judge.js` | re-grades published cloud rows with the judge; agreement in `judge-calibration.csv` |
| `bench/history.csv` | per-category scores of every run (committed) |
| `bench/legacy/` | the paper's model profiles and run configs, kept for reproducibility |
| `/Volumes/Data/sd-ai-bench/runs/` | raw results, generated experiments, summaries (not in git) |

## Weekly routine

```bash
# 1. pull a new model onto the drive (checks free space first)
node bench/intake.js add --repo unsloth/New-Model-GGUF --include "*Q8_0*" \
  --name new-model-q8 --alias New-Model-Q8 --backend llamacpp --quant Q8_0

# 2. plumbing check (~minutes): one variation, first test group of each category
node bench/sweep.js --profile bench/profiles/new-model-q8.json --tier smoke

# 3. add it to bench/queue.json, then run the queue (overnight)
caffeinate -i node bench/queue.js

# 4. compare
node bench/report.js --board cld --cloud
node bench/report.js --board discuss --cloud
node bench/report.js --board sfd --cloud
```

### The Discussion judge

Discussion answers, and two SFD categories (`variableDocumentation`,
`quantitativeErrorFixing`), are graded by an LLM judge. Upstream uses a cloud model
(`config.evalModel`); here a **local judge** grades every judged verdict, local and
cloud alike (`bench/judge.json`: gpt-oss-120b Q8, reasoning high, temp 0.1, port 8189).
It never shares memory with the model under test: a sweep leaves its judged answers
ungraded (`NEEDS_REGRADE.json`, kept out of `history.csv`), and once the model's server
is down the queue runs `node bench/regrade.js --all`, which starts the judge, grades, and
stops it. Rows record the judge that graded them (`row.judge`); changing `judge.json`
makes `regrade.js` grade them again.

The cloud baselines are re-graded by the same judge:

```bash
node bench/calibrate-judge.js               # Discussion: six configs, frontier to small open models
node bench/calibrate-judge.js --board sfd   # SFD's judged categories, same six models
node bench/calibrate-judge.js --all         # every current-generation config
```

This writes the re-judged rows to `$BENCH_ARCHIVE/calibration/` (the published file is
never touched) and agreement with upstream's verdicts per config to
`bench/judge-calibration.csv`. `report.js --board discuss|sfd --cloud` then shows re-judged
cloud configs with the local judge's verdicts on their judged rows, and marks the rest
`(upstream judge)`.

The judge is also a contestant: gpt-oss-120b's own Discussion score is self-graded, so
read it with that in mind.

Stop the queue after the current model: `touch /Volumes/Data/sd-ai-bench/STOP`.
Re-running a stopped or crashed sweep resumes from its `_in_progress.jsonl`.

## Method

Fixed across runs: KV cache unquantised, seed 4242, sequential requests. Context is each
model's native maximum, capped at 256k. A model that spends its whole `maxTokens` budget
without finishing (usually reasoning that never reaches an answer) fails that test, with
no retries: the seed is fixed, so a retry repeats it. (The paper used 64k; the `covidDelayErrors`
Discussion tests need up to ~153k tokens.) A prompt that does not fit a model's window is
scored as a failed test, not an outage — that is a real limit of the model.

Reasoning models (thinking on by default) override `quick` with the paper's reasoning
setting (0.1 / 0.95) and the vendor's recommended sampling, since greedy decoding tends
to send them into thinking loops; their reasoning effort is pinned to "high" through the
chat template so models are compared at the same effort.

| Tier | Variations (temp / top_p / top_k) | Engines | Use |
|---|---|---|---|
| `smoke` | 0 / 1.0 | qualitative, seldon | new model or backend works at all |
| `quick` | 0 / 1.0 · 0 / 0.9 / 20 | qualitative, seldon | default weekly run |
| `full` | the paper's four | + qualitative-zero | headline models, ~monthly |

On SFD, reasoning profiles run one variation, the vendor's recommended sampling (the
profile entry marked `vendor: true`; `reasoning-profile.js` sets it). Its 93 tests take up
to ~20 min each on a reasoning model, so two variations would take days, and at 0.1 / 0.95
DeepSeek V4.1 looped to the token cap on most failures, which measures looping, not SFD.

A profile can override its variations (`"variations": {"quick": [...]}`) and exclude
test groups (`"excludeGroups": {"discuss": ["covidDelayErrors"]}`).

Model ids are prefixed `local:` so they always route to the local server, whatever the
name (`deepseek-*` and `gpt-*` otherwise route to cloud APIs). `temperature` is passed
through on the local path only; upstream dropped it for cloud models.

**Comparability with the paper:** the paper's Discussion scores were graded by
upstream's cloud judge, and upstream has since changed that judge (now
`gemini-3.8-flash`); from here on the local judge grades everything. Discussion scores from
before and after are not directly comparable; the reference model (DeepSeek V4 Flash Q8_K_XL, kept on the
drive) anchors comparisons from here on.

## Backends

| Backend | Server | Notes |
|---|---|---|
| `llamacpp` | `llama-server` (Homebrew) | grammar-constrained JSON from `response_format`; preferred for GGUF |
| `lmstudio` | LM Studio via `lms` | for MLX models LM Studio indexes; turn **Structured Output ON** for the model |
| `mlx` | `mlx_lm.server` from `~/venvs/mlx` | no grammar enforcement — profiles set `structuredOutput: false` (prompt-level JSON) |

Server logs: `$TMPDIR/bench-server-<alias>.log`.

## Disk

`/Volumes/AI_Model_Drive` is a rotating cache; nothing on it is in regular use. Keep the
reference model, run what is queued, `removeAfter: true` in the queue (or
`intake.js remove`) when done. Results are never stored with the weights.
