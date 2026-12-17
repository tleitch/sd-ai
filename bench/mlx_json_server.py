"""mlx_lm.server with JSON-schema constrained output, for the SFD board.

sd-ai's quantitative engine refuses a model without structured output, and
mlx_lm.server ignores `response_format`. This launcher adds it: a request with
`response_format: {type: "json_schema", json_schema: {schema: ...}}` gets an
llguidance grammar as a logits processor, so its answer must match the schema,
as llama.cpp's json_schema grammar does. Everything else is mlx_lm.server
unchanged; requests without a schema are untouched.

Reasoning models think before they answer, so the grammar is lazy: it starts
only once the generated text ends with an answer marker: --json-after if given,
else the tokenizer's end-of-thinking marker, else the markers mlx_lm's response
format uses to enter the answer (Muse Spark: "to=user<|message|>"), else
gpt-oss's "<|channel|>final<|message|>". If the prompt has already closed
thinking, it starts at once.

gpt-oss writes its reasoning and its answer in separate "channels", which
mlx_lm.server does not parse, so the reply would carry both. For such models
(detected from the vocabulary) the answer is the final channel and the
analysis channel goes to `reasoning`, as llama.cpp returns them, and the
grammar waits for "<|channel|>final<|message|>".

--batch-ignore-seed drops each request's `seed`. mlx_lm.server batches only
requests without a seed, so parallel runs need it; a batched run cannot be
reproduced token for token anyway.

--memory-log-seconds N logs MLX's active, cached and peak memory every N seconds
and then empties MLX's buffer cache. Long Muse Spark runs died with "[metal::malloc]
Resource limit (499000) exceeded", a cap on the number of Metal buffers; the log shows
whether the live buffers grow or only the cache.

  python bench/mlx_json_server.py --model <weights> [--json-after TEXT]
      [--batch-ignore-seed] [--memory-log-seconds N] [any mlx_lm.server option]
"""

import argparse
import json
import logging
import sys
import threading
import time

import mlx.core as mx
import numpy as np
from llguidance import LLMatcher
from llguidance.hf import from_tokenizer
from llguidance.numpy import allocate_token_bitmask, fill_next_token_bitmask

import mlx_lm.server as S

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--json-after", default=None)
_pre.add_argument("--batch-ignore-seed", action="store_true")
_pre.add_argument("--memory-log-seconds", type=float, default=0)
OPTS, _rest = _pre.parse_known_args()
sys.argv = [sys.argv[0], *_rest]

# Whitespace between JSON tokens is capped, as in llama.cpp's json_schema grammar; with
# unlimited whitespace a model can pad an answer with newlines until it hits the token cap.
# Unsupported schema keywords are ignored rather than rejected.
JSON_OPTIONS = {"whitespace_flexible": True, "whitespace_pattern": r"[\x20\x0A\x0D\x09]{0,20}", "lenient": True}

_local = threading.local()
_state = {"tokenizer": None, "lltok": {}, "grammars": {}}
_lock = threading.Lock()
log = logging.getLogger("mlx_json_server")


def _find_last(seq, sub):
    """Index just past the last occurrence of sub in seq, or -1."""
    n = len(sub)
    if n == 0:
        return -1
    for i in range(len(seq) - n, -1, -1):
        if tuple(seq[i:i + n]) == tuple(sub):
            return i + n
    return -1


class SchemaProcessor:
    """Logits processor that enforces one request's JSON schema."""

    def __init__(self, schema):
        self.schema = schema
        self.tok = _state["tokenizer"]
        self.triggers = _answer_markers(self.tok)
        self.think_start = tuple(getattr(self.tok, "_think_start_tokens", None) or ())
        self.think_end = tuple(getattr(self.tok, "_think_end_tokens", None) or ())
        self.window = 8 + max((len(self.tok._tokenizer.encode(t, add_special_tokens=False))
                               for t in self.triggers), default=0)
        self.generated = []
        self.calls = 0
        self.active = not self.triggers
        self.matcher = None
        self.failed = False

    def _hit(self):
        """True if the generated text now ends with an answer marker. Matched on text,
        not tokens: a marker can tokenize differently in context than on its own."""
        tail = self.tok._tokenizer.decode(self.generated[-self.window:], skip_special_tokens=False)
        return any(tail.endswith(t) for t in self.triggers)

    def _matcher(self, n_vocab):
        with _lock:
            lltok = _state["lltok"].get(n_vocab)
            if lltok is None:
                lltok = from_tokenizer(self.tok._tokenizer, n_vocab=n_vocab,
                                       eos_token=sorted(self.tok.eos_token_ids))
                _state["lltok"][n_vocab] = lltok
            key = json.dumps(self.schema, sort_keys=True)
            grammar = _state["grammars"].get(key)
            if grammar is None:
                grammar = LLMatcher.grammar_from_json_schema(self.schema, overrides=JSON_OPTIONS)
                _state["grammars"][key] = grammar
        m = LLMatcher(lltok, grammar, log_level=0)
        if m.is_error():
            raise ValueError(m.get_error())
        return lltok, m

    def __call__(self, tokens, logits):
        self.calls += 1
        toks = tokens.tolist() if hasattr(tokens, "tolist") else list(tokens)
        toks = toks[0] if toks and isinstance(toks[0], list) else toks
        if self.calls == 1:
            # The context is the prompt. If the template already closed thinking
            # (e.g. "<think></think>"), constrain from the first token.
            if not OPTS.json_after and self.think_start and self.think_end:
                if _find_last(toks, self.think_end) > _find_last(toks, self.think_start):
                    self.active = True
        else:
            new = toks[-1]
            if self.matcher is not None:
                if not self.matcher.consume_token(new):
                    self.failed = True
                    log.warning("schema matcher rejected a token: %s", self.matcher.get_error())
            else:
                self.generated.append(new)
                if not self.active and self._hit():
                    self.active = True
        if not self.active or self.failed:
            return logits
        n_vocab = logits.shape[-1]
        if self.matcher is None:
            try:
                self.lltok, self.matcher = self._matcher(n_vocab)
                self.bitmask = allocate_token_bitmask(1, n_vocab)
            except Exception as e:  # an unusable schema leaves the answer unconstrained
                log.warning("cannot build schema grammar: %s", e)
                self.failed = True
                return logits
        if self.matcher.is_error():
            self.failed = True
            return logits
        fill_next_token_bitmask(self.matcher, self.bitmask, 0)
        bits = np.unpackbits(self.bitmask.view(np.uint8), bitorder="little")[:n_vocab].astype(bool)
        allowed = mx.array(bits).reshape(1, n_vocab) if logits.ndim == 2 else mx.array(bits)
        return mx.where(allowed, logits, mx.array(-float("inf"), dtype=logits.dtype))


# Capture the tokenizer the server loads.
_orig_load = S.ModelProvider.load


def _load(self, *a, **kw):
    out = _orig_load(self, *a, **kw)
    _state["tokenizer"] = self.tokenizer
    return out


S.ModelProvider.load = _load

# Read response_format (and drop seed if asked) where the request body is parsed.
_orig_handle = S.APIHandler.handle_completion


def _handle(self, request, stop_words):
    rf = self.body.get("response_format") if isinstance(self.body, dict) else None
    schema = None
    if isinstance(rf, dict) and rf.get("type") == "json_schema":
        schema = (rf.get("json_schema") or {}).get("schema")
    _local.schema = schema
    if OPTS.batch_ignore_seed:
        self.seed = None
    try:
        return _orig_handle(self, request, stop_words)
    finally:
        _local.schema = None


S.APIHandler.handle_completion = _handle

# GenerationArguments is built in the request thread; carry the schema on it. (A dataclass
# ignores a __post_init__ added after it is defined, so wrap the constructor the module calls.)
_GenArgs = S.GenerationArguments


def _gen_args(*a, **kw):
    obj = _GenArgs(*a, **kw)
    obj.json_schema = getattr(_local, "schema", None)
    return obj


S.GenerationArguments = _gen_args

# Add the schema processor wherever the server builds a request's processors.
_orig_make = S._make_logits_processors


def _make(args):
    procs = list(_orig_make(args) or [])
    schema = getattr(args, "json_schema", None)
    if schema is not None:
        procs.append(SchemaProcessor(schema))
    return procs


S._make_logits_processors = _make

HARMONY_FINAL = "<|channel|>final<|message|>"
_HARMONY_END = ("<|return|>", "<|end|>", "<|call|>", "<|endoftext|>")


def _is_harmony(tok):
    try:
        vocab = tok._tokenizer.get_vocab()
    except Exception:
        return False
    return "<|channel|>" in vocab and "<|message|>" in vocab and "<|start|>" in vocab


def _answer_markers(tok):
    """Text that comes just before the answer: --json-after if given; else the
    end-of-thinking marker; else, for a model whose mlx_lm response format has
    states (Muse Spark: "to=user<|message|>"), every marker that enters the answer
    state; else gpt-oss's final channel. None found: constrain from the start."""
    if OPTS.json_after:
        return [OPTS.json_after]
    if getattr(tok, "has_thinking", False) and getattr(tok, "think_end", None):
        return [tok.think_end]
    fmt = getattr(tok, "_response_format", None) or {}
    marks = [m for state, moves in (fmt.get("transitions") or {}).items() if state != "normal"
             for m, target in moves if target == "normal"]
    if marks:
        return marks
    if _is_harmony(tok):
        return [HARMONY_FINAL]
    return []


def split_harmony(text):
    """Split a gpt-oss reply into (reasoning, answer); None if it has no final channel."""
    if HARMONY_FINAL in text:
        reasoning, answer = text.rsplit(HARMONY_FINAL, 1)
    elif "assistantfinal" in text:  # the same reply with special tokens stripped
        reasoning, answer = text.rsplit("assistantfinal", 1)
    else:
        return None
    for marker in _HARMONY_END:
        answer = answer.replace(marker, "")
    for marker in ("<|channel|>analysis<|message|>", "<|end|>", "<|start|>assistant", "<|start|>"):
        reasoning = reasoning.replace(marker, "")
    if reasoning.startswith("analysis"):
        reasoning = reasoning[len("analysis"):]
    if reasoning.endswith("assistant"):
        reasoning = reasoning[: -len("assistant")]
    return reasoning.strip(), answer.strip()


_orig_response = S.APIHandler.generate_response


def _response(self, text, finish_reason, *a, **kw):
    if not self.stream and text and _state["tokenizer"] is not None and _is_harmony(_state["tokenizer"]):
        parts = split_harmony(text)
        if parts is not None:
            reasoning, text = parts
            kw["reasoning_text"] = "\n".join(x for x in (kw.get("reasoning_text"), reasoning) if x)
    return _orig_response(self, text, finish_reason, *a, **kw)


S.APIHandler.generate_response = _response

# mlx_lm's BatchKVCache advances its per-row offset lazily (offset = offset + n) on every
# decode step. A layer with rotary positions reads the offset, which evaluates it; a layer
# without them (Muse Spark's every fourth, full-attention layer) never does, so the chain of
# additions keeps one small Metal buffer per step alive until the batch empties. Four long
# answers in parallel reached MLX's 499000-buffer cap ("[metal::malloc] Resource limit").
# Evaluating the offset now and then keeps the chain short. mlx-lm PR #1911 (open) fixes
# this upstream by evaluating every cache's state each step; drop this once it is released.
from mlx_lm.models.cache import BatchKVCache

_OFFSET_EVAL_EVERY = 256
_orig_bkv_update = BatchKVCache.update_and_fetch


def _bkv_update(self, keys, values):
    out = _orig_bkv_update(self, keys, values)
    n = getattr(self, "_offset_updates", 0) + 1
    if n >= _OFFSET_EVAL_EVERY:
        mx.async_eval(self.offset)
        n = 0
    self._offset_updates = n
    return out


BatchKVCache.update_and_fetch = _bkv_update


def _memory_monitor(every):
    gb = 1024 ** 3
    while True:
        time.sleep(every)
        active, cached, peak = mx.get_active_memory(), mx.get_cache_memory(), mx.get_peak_memory()
        mx.clear_cache()
        log.info("MLX memory: active %.2f GB, cache %.2f GB (cleared), peak %.2f GB",
                 active / gb, cached / gb, peak / gb)


if __name__ == "__main__":
    if OPTS.memory_log_seconds > 0:
        threading.Thread(target=_memory_monitor, args=(OPTS.memory_log_seconds,), daemon=True).start()
    S.main()
