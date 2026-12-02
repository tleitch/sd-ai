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
| `bench/judge.json`, `judge.js` | the judges: Gemini 3.8 Flash (primary), gpt-oss-120b (second) |
| `bench/regrade.js` | grades judged rows not yet graded by a judge |
| `bench/calibrate-judge.js` | re-grades published cloud rows with a judge; agreement in `judge-calibration.csv` |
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

### The judge

Discussion answers, and two SFD categories (`variableDocumentation`,
`quantitativeErrorFixing`), are graded by an LLM judge (`bench/judge.json`).

- **Primary: `gemini-3.8-flash`**, upstream's own judge (`config.evalModel`), so local rows
  are graded exactly as the published cloud rows are. It needs `GEMINI_API_KEY`, read from
  `$BENCH_ARCHIVE/judge.env` (`export GEMINI_API_KEY=...`). Being a cloud model, it grades
  during the sweep; a judge failure (outage, billing) leaves rows ungraded
  (`NEEDS_REGRADE.json`, kept out of `history.csv`).
- **Second: gpt-oss-120b Q8** (reasoning high, temp 0.1, port 8189), local, run only while
  no model is loaded. Kept as a robustness check on the primary.

After each judged model the queue runs `node bench/regrade.js --judged`, which grades every
run with a row the primary has not graded: new runs, rows left by a judge outage, and runs
graded by an earlier judge. The primary's verdict is the row's verdict (`row.judge`); a
verdict it replaces moves to `row.otherJudges`, and the run is re-scored (its
`history.csv` rows are replaced). A second judge adds verdicts without changing scores:

```bash
node bench/regrade.js --judged --judge gpt-oss-120b-q8   # needs the GPU: run between models
```

Calibration re-grades published cloud rows with a judge:

```bash
node bench/calibrate-judge.js --judge gemini-3.8-flash               # Discussion, six configs
node bench/calibrate-judge.js --judge gemini-3.8-flash --board sfd   # SFD's judged categories
node bench/calibrate-judge.js --judge gpt-oss-120b-q8 [--board sfd]  # second judge
node bench/calibrate-judge.js --all                                   # every current-generation config
```

Results go to `$BENCH_ARCHIVE/calibration/<mode>-<judge>.json` (the published file is never
touched); agreement with the published verdicts, per judge and config, to
`bench/judge-calibration.csv`. For Gemini 3.8 Flash this measures how repeatable upstream's
grading is. With the upstream judge as primary, `report.js --cloud` uses the published
cloud rows as they are; were the primary changed, it would use that judge's calibration
rows and mark the rest `(upstream judge)`.

Every judge is also a contestant (Gemini 3.8 Flash and gpt-oss-120b both have rows), so
their own judged scores are self-graded.

Stop the queue after the current model: `touch /Volumes/Data/sd-ai-bench/STOP`.
Re-running a stopped or crashed sweep resumes from its `_in_progress.jsonl`.

## Method

Fixed across runs: KV cache unquantised, seed 4242, sequential requests (except the parallel profiles below). Context is each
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

### Parallel runs (top models only)

Requests are sequential by default. Almost all of a run's time is single-stream decoding,
which leaves most of the machine idle. A profile with `"parallel": N` (llama.cpp or MLX backend)
runs N tests at once instead. `sweep.js` starts llama-server with
`-np N --kv-unified-per-slot <context>`, so each slot keeps the model's full window, or
mlx_lm.server with `--decode-concurrency N --prompt-concurrency 1`, and
`evals/run.js` keeps at most N tests in flight (`experiment.concurrency`), one engine
config after another. `--parallel N` on the command line overrides the profile, and
`--parallel 1` forces a serial run.

Only the top models we rerun most are set to parallel 4: Muse Spark Open, DeepSeek V4.1
Flash and gpt-oss-120b (high). Batched decoding does not reproduce a serial run's tokens
exactly, so a parallel run is a new sample, not a repeat. It records `parallel` in the
run's `profile.json` and in the summary header. Keep the serial runs as the paper's
reference.

Model ids are prefixed `local:` so they always route to the local server, whatever the
name (`deepseek-*` and `gpt-*` otherwise route to cloud APIs). `temperature` is passed
through on the local path only; upstream dropped it for cloud models.

**Comparability with the paper:** the paper's Discussion scores were graded by
upstream's cloud judge of the time (Gemini 3.6/3.7 Flash); upstream now uses, and this
bench grades with, `gemini-3.8-flash`. Discussion scores from before and after are not
directly comparable; the reference model (DeepSeek V4 Flash Q8_K_XL, kept on the
drive) anchors comparisons from here on.

## Backends

| Backend | Server | Notes |
|---|---|---|
| `llamacpp` | `llama-server` (Homebrew) | grammar-constrained JSON from `response_format`; preferred for GGUF |
| `lmstudio` | LM Studio via `lms` | for MLX models LM Studio indexes; turn **Structured Output ON** for the model |
| `mlx` | `bench/mlx_json_server.py` (`mlx_lm.server` plus JSON-schema output) in `~/venvs/mlx` | grammar-constrained JSON from `response_format`, so SFD runs on MLX; needs `uv pip install --python ~/venvs/mlx/bin/python llguidance` |

Server logs: `$TMPDIR/bench-server-<alias>.log`.

`mlx_json_server.py` adds three things to `mlx_lm.server` and leaves the rest alone:

- **JSON-schema output.** sd-ai's SFD (quantitative) engine refuses a model without
  structured output. The wrapper turns a request's `response_format` JSON schema into an
  llguidance grammar applied as a logits processor, as llama.cpp does. The grammar waits
  for the answer: the end-of-thinking marker (`</think>` for DeepSeek), the answer header
  mlx_lm's response format defines (Muse Spark: `to=user<|message|>`), gpt-oss's final
  channel, or `"jsonAfter"` in the profile. It caps whitespace between JSON tokens at 20
  characters.
- **gpt-oss channels.** mlx_lm does not parse gpt-oss's analysis and final channels, so the
  wrapper returns the final channel as the answer and the analysis channel as `reasoning`.
- **`--batch-ignore-seed`** (passed for parallel profiles). mlx_lm.server batches only
  requests without a seed.

MLX profiles written before 2 December 2026 set `structuredOutput: false`; remove it to use
the grammar.

## Disk

`/Volumes/AI_Model_Drive` is a rotating cache; nothing on it is in regular use. Keep the
reference model, run what is queued, `removeAfter: true` in the queue (or
`intake.js remove`) when done. Results are never stored with the weights.
