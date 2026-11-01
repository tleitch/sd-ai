# Local LLM Benchmarking — Plan & Status

> Living document. Update as runs complete and new models are added.

## Goal

Understand whether local LLMs can meaningfully replace cloud models for the CLD/causal reasoning tasks this project runs — and isolate which variables matter: the model, quantization method, inference backend, and sampling parameters.

Every run uses controlled conditions: **64K context, KV cache quant off, seed 4242**, four parameter variations per model.

---

## Model Run Status

| Model | Backend | Quant | Structured Output | Status |
|---|---|---|---|---|
| DeepSeek V3.2 671B | llama.cpp | Q4_K_M | OFF (llama.cpp handles json_schema natively) | ✅ Done (4 variations) |
| Qwen 3.5 397B | llama.cpp | Q4_K_M | OFF (llama.cpp handles json_schema natively) | ✅ Done (4 variations — early run, pre-fixes) |
| GLM-5 | mlx_lm | MLX-4 | OFF (not enabled during runs) | ✅ Done (4 variations, strict JSON) |
| DeepSeek V3.2 671B | mlx_lm | MLX-5.5 | ON (grammar-enforced, schema from request) | 🔄 Running |
| Kimi K2.5 | mlx_lm | DQ3_K_M | TBD | 🔜 Planned — start via mlx_lm with `--max-kv-cache-size 65536` |

---

## Parameter Variations (all models)

| # | temp | top_p | top_k | seed | Intent |
|---|---|---|---|---|---|
| 1 | 0 | 1.0 | off | 4242 | Greedy / fully deterministic |
| 2 | 0 | 0.9 | 20 | 4242 | Nucleus + top-k constrained |
| 3 | 0 | 0.95 | off | 4242 | Nucleus only |
| 4 | 0.1 | 0.95 | off | 4242 | Slight temperature with nucleus |

Each model: **2 engines × 53 tests × 4 variations = 424 tests total**.

---

## Key Comparisons

**1. Local vs Cloud**
DeepSeek V3.2 (local, Q4_K_M) already scores 62–70% vs cloud tier at 72–89%. How close can MLX versions get?

**2. Backend: llama.cpp vs MLX** *(same model, different runtime)*
Both Qwen 3.5 and DeepSeek V3.2 have GGUF and MLX versions. MLX is native Apple Silicon — potentially higher effective quality at the same parameter count. Most benchmarks don't isolate this variable.

**3. Parameter sensitivity**
Early DeepSeek results: `top_k=20` improves conformance (+22%) but slightly hurts translation. Is this consistent across models? Does a small temperature (0.1) help on harder categories like causal reasoning?

**4. Reasoning model behaviour** *(GLM-5, Kimi)*
Reasoning models generate chain-of-thought before answering. Does this help on causal reasoning (where all models currently struggle at 0–33%)?

---

## Engines Tested

| Engine | Description |
|---|---|
| `qualitative` | Few-shot prompted CLD extraction |
| `qualitative-zero` | Zero-shot CLD extraction |

---

## Test Categories

| Category | What it tests |
|---|---|
| `qualitativeTranslation` | Extract causal relationships from text |
| `conformance` | Structural correctness of output |
| `qualitativeCausalReasoning` | Multi-hop causal inference |
| `qualitativeIteration` | Iterative model refinement |

---

## Interim Results (cloud baseline + completed local runs)

| Model | Backend | Trans | Conform | Causal | Iter | Overall |
|---|---|---|---|---|---|---|
| Gemini 2.5 Flash | cloud | 100% | 83% | 33% | 88% | **89%** |
| Gemini 3.1 Pro Preview | cloud | 100% | 72% | 0% | 100% | **85%** |
| GPT-5.1 | cloud | 96% | 72% | 0% | 100% | **83%** |
| Claude Sonnet 4.5 | cloud | 96% | 83% | 33% | 63% | **83%** |
| Claude Opus 4.6 | cloud | 96% | 72% | 33% | 63% | **79%** |
| DeepSeek V3.2 Q4_K_M (best param) | llama.cpp | 92% | 61% | 0% | 50% | **70%** |
| DeepSeek V3.2 Q4_K_M (greedy) | llama.cpp | 75% | 61% | 33% | 38% | **62%** |
| GLM-5 MLX-4 (t=0.1, best) | mlx_lm | — | — | — | — | *pending analysis* |
| Qwen 3.5 397B Q4_K_M | llama.cpp | 13–29% | 33% | 0% | 0% | **11–25%** ⚠️ |
| DeepSeek V3.2 MLX-5.5 | mlx_lm | — | — | — | — | *running* |

> ⚠️ Qwen 3.5 results are from an early run before infrastructure fixes. Do not cite.

---

## LM Studio Settings — Methodology

All local models run via LM Studio's OpenAI-compatible endpoint. Two settings significantly affect result quality:

### Structured Output

Controls whether LM Studio enforces grammar-constrained decoding based on the JSON schema sent in `response_format`.

- **OFF**: The schema is forwarded to the model but not enforced. The model may ignore it and return prose.
- **ON**: Grammar constraints are applied. Responses must conform to the schema — eliminates Bad JSON errors for non-reasoning models.

**llama.cpp backend** (GGUF models): Handles `json_schema` natively regardless of the LM Studio toggle. Zero Bad JSON errors observed for DeepSeek V3.2 Q4_K_M and Qwen 3.5 Q4_K_M even with Structured Output OFF.

**mlx_lm backend** (MLX models): Requires Structured Output ON for grammar enforcement. With it OFF, GLM-5 had ~44% Bad JSON failures and DeepSeek MLX had ~66% failures (now ~0% with it ON). When enabling, leave the schema text field empty — LM Studio uses the schema from the API request.

| Model | Setting | Bad JSON rate | Notes |
|---|---|---|---|
| DeepSeek V3.2 Q4_K_M | OFF | ~0% | llama.cpp handles json_schema natively |
| Qwen 3.5 397B Q4_K_M | OFF | ~0% | llama.cpp handles json_schema natively |
| GLM-5 MLX-4 | OFF | ~44% | mlx_lm requires toggle ON |
| DeepSeek V3.2 MLX-5.5 | ON | ~0% | Grammar enforcement active |

### Reasoning Parsing

For reasoning models that emit `<think>...</think>` blocks: when ON, LM Studio strips the thinking content and returns only the final answer in `content`. When OFF, raw reasoning chain appears in the response — unparseable as JSON.

- **DeepSeek V3.2 MLX**: Reasoning Parsing ON with `<think>`/`</think>` tags. Thinking mode must also be forced via `--chat-template-config thinking_mode:chat` in LM Studio.
- **GLM-5**: No reasoning parsing needed — model puts thinking in `reasoning_content`, answer in `content`. LLMWrapper falls back to `reasoning_content` automatically.

---

## Known Issues

| Issue | Impact | Next step |
|---|---|---|
| GLM-5 structured output was OFF | Bad JSON failures affected accuracy | Completed runs document this; future reruns should use structured output ON |
| Qwen 3.5 GGUF early run | Results from pre-fix infrastructure | Already re-run with fixes applied |
| Kimi K2.5 previous OOM (256K KV cache default on mlx_lm) | No results yet | Re-run with `--max-kv-cache-size 65536 --trust-remote-code` |
| DeepSeek V3.2 MLX context loaded at 202k | Unfair comparison (first run) | Fixed in model profile; re-runs use 64k |

---

## Infrastructure

- `evals/model-profiles/` — model identity, quantization, backend, context, KV cache settings
- `evals/run-configs/` — parameter sweeps; one file per model, fully re-runnable
- `evals/run-config.js` — orchestrates sweep, builds self-describing output filenames, updates leaderboard
- `evals/compare-models.js` — cross-model/backend comparison table, filterable by engine and category
- `utilities/LLMWrapper.js` — `reasoning_content` fallback for reasoning models (GLM-5, Kimi)

### Running a sweep
```bash
npm run evals:sweep -- --run-config evals/run-configs/<config>.json
```

### Comparing results across models
```bash
node evals/compare-models.js <file1>_full_results.json <file2>_full_results.json
# optional filters:
#   --engine qualitative
#   --category conformance
```

### Starting Kimi via mlx_lm
```bash
mlx_lm.server \
  --model "/Volumes/AI_Model_Drive/model/lmstudio/mlx-community/Kimi-K2.5-mlx-DQ3_K_M-q8" \
  --max-kv-cache-size 65536 \
  --port 8080 \
  --trust-remote-code
```
