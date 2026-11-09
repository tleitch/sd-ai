# llama.cpp issue — posted as https://github.com/ggml-org/llama.cpp/issues/31950 (2026-11-09)

**Title:** `server: Muse Spark Open — every grammar fails "Failed to initialize samplers" (generation prompt '<|start|>assistant'); response_format ignored`

---

### Name and Version

```
version: 0.9.0 (build 12110, commit cd959bae9)
built with AppleClang 21.0.0.21000401 for Darwin arm64
```
Also seen on 0.8.0 (Homebrew).

### Operating systems

macOS 26.4.1

### GGML backends

Metal

### Hardware

Mac Studio M3 Ultra, 512 GB

### Models

`unsloth/Muse-Spark-Open-816B-A42B-GGUF`, `UD-Q3_K_XL` (10 shards)

### Problem description & steps to reproduce

On Muse Spark Open, llama-server cannot build a grammar sampler for any grammar. A
schema as small as `{a: string}` fails, and so does a raw `root ::= "yes" | "no"`.
The same build enforces `json_schema` correctly on DeepSeek V4 Flash (GGUF Q8_K_XL),
so the problem looks specific to this model's chat format, not to grammar support in
general.

Server:

```bash
llama-server -m Muse-Spark-Open-816B-A42B-UD-Q3_K_XL-00001-of-00010.gguf \
  --port 8089 -c 196608 -ngl 999 --jinja --seed 4242 \
  --chat-template-kwargs '{"reasoning_effort":"high"}'
```

**1. Top-level `json_schema` → HTTP 400**

```bash
curl -s http://127.0.0.1:8089/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages":[{"role":"user","content":"hi"}], "max_tokens":50,
  "json_schema":{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}}'
```
```
{"error":{"code":400,"message":"Failed to initialize samplers: std::exception","type":"invalid_request_error"}}
```

Server log (`-lv 3`), with a two-key schema. The grammar is well-formed; note the generation prompt:

```
E common_sampler_init: error initializing grammar sampler for grammar:
answer-kv ::= "\"answer\"" space ":" space string
char ::= [^"\\\x7F\x00-\x1F] | [\\] (["\\bfnrt] | "u" [0-9a-fA-F]{4})
integer ::= ("-"? integral-part)
integral-part ::= [0] | [1-9] [0-9]{0,15}
n-kv ::= "\"n\"" space ":" space integer
root ::= "{" space answer-kv "," space n-kv space "}"
space ::= | " " | "\n"{1,2} [ \t]{0,20}
string ::= "\"" char* "\""

Generation prompt:
'<|start|>assistant'
E srv    send_error: task id = 1858, error: Failed to initialize samplers: std::exception
```

**2. Raw GBNF → HTTP 500**

```bash
curl -s http://127.0.0.1:8089/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages":[{"role":"user","content":"Say hello"}], "max_tokens":800, "temperature":0.1,
  "grammar":"root ::= \"yes\" | \"no\""}'
```
```
{"error":{"code":500,"message":"The model produced output that does not match the expected peg-native format","type":"server_error"}}
```

**3. `response_format: {type: "json_schema", ...}`** returns HTTP 200 with
unconstrained output: the model writes JS-style objects with unquoted keys, which a
grammar would have prevented. No error or warning is logged. This is the worst of the
three for clients, because nothing tells them that the schema was not applied.

**4. Turning reasoning off to rule it out isn't possible:** the template rejects
`reasoning_effort: "none"` (`raise_exception('Unsupported reasoning_effort: ...')`),
so every request goes through the reasoning/PEG path.

Expected: the grammar applies to the final answer after the reasoning block, as it does
for other reasoning models. At minimum, `response_format` should fail loudly the way
`json_schema` does.

**A guess, not verified:** Muse uses harmony-style tokens (the loader re-flags
`<|start|>` and `<|message|>` as USER_DEFINED). The sampler may be validating or
pre-feeding the generation prompt `<|start|>assistant` against the answer grammar, or
the PEG parser may not recognise where Muse's final channel starts.

Possibly related: #29006 (JSON Schema grammar fails on chat-template control tokens)
and #31328 (LFM3: response_format fails, fixed by #31374). That fix is in this build,
and the symptom here is different (sampler init, not an empty grammar stack).

### First Bad Commit

Unknown. It fails on 0.8.0 and on 0.9.0, and no build has worked.

### Relevant log output

The log above was captured with `-lv 3`; I can attach the full log.
