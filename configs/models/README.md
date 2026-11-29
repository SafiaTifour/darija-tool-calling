# Model configs and serving commands

One 48 GB GPU fits one model at a time. Serve a model, run the two modes, stop
the server, move to the next model. Freeze `revision:` to the exact HF commit
before the main run (see `scripts/03_pin_revisions.py`).

## Native tool calling

```bash
# Qwen3-Coder-30B-A3B (FP8 on Ada/Hopper; use awq or gptq on Ampere)
vllm serve Qwen/Qwen3-Coder-30B-A3B-Instruct \
  --served-model-name qwen3-coder-30b-a3b \
  --tensor-parallel-size 1 --max-model-len 16384 --gpu-memory-utilization 0.88 \
  --quantization fp8 \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml

Qwen3-Coder's template writes `<tool_call><function=name><parameter=key>value</parameter>`;
`hermes` only understands the JSON form and returns that XML as plain content
(every row then scores as no-call). If the server cannot be restarted, the model
YAML's `response_tool_parser: qwen3_xml` lets the runner parse that XML itself;
the row records `parse_channel`.

# Qwen3-8B (BF16 fits)
vllm serve Qwen/Qwen3-8B --served-model-name qwen3-8b \
  --max-model-len 16384 --gpu-memory-utilization 0.88 \
  --enable-auto-tool-choice --tool-call-parser hermes

# Mistral-Small-3.2-24B (FP8; the checkpoint emits [TOOL_CALLS])
vllm serve mistralai/Mistral-Small-3.2-24B-Instruct-2506 \
  --served-model-name mistral-small-3-24b \
  --max-model-len 16384 --gpu-memory-utilization 0.88 --quantization fp8 \
  --enable-auto-tool-choice --tool-call-parser mistral

# gpt-oss-20b (native MXFP4; reasoning effort fixed low in the request body)
vllm serve openai/gpt-oss-20b --served-model-name gpt-oss-20b \
  --max-model-len 16384 --gpu-memory-utilization 0.88 \
  --enable-auto-tool-choice --tool-call-parser openai --reasoning-parser openai_gptoss
```

Check the exact flags against the installed vLLM version
(`vllm serve --help=all`); flags have moved between releases. The runner records
the `/models` response in `runs/logs/<run_id>.json`.

`15_run_all.py` always adds `--enforce-eager` (config key `enforce_eager`,
default true). vLLM 0.33 compiles the model with torch-inductor at startup,
which shells out to a C compiler; the school container has none, so every engine
died with `InductorError: Failed to find C compiler`. Eager mode skips
compilation and CUDA graphs and costs throughput, not accuracy. Where `gcc` is
available, set `enforce_eager: false` in the model YAML to restore compile mode.

`enable_thinking: false` is not a serve flag: it goes in `extra_body` in the
model YAML and is sent with every request. vLLM 0.33 rejected the old
`--chat-template-kwargs` server flag, so `15_run_all.py` no longer passes it.

## Prompt mode

Gemma-3-27B is served **without** tool flags; the runner sends BFCL's default
prompt format and parses the output with BFCL's AST parser:

```bash
vllm serve google/gemma-3-27b-it --served-model-name gemma-3-27b \
  --max-model-len 16384 --gpu-memory-utilization 0.88 --quantization fp8
```

This is a different tool-use protocol from native calling; results are reported
in a separate block and never pooled with native models.

## Request settings (frozen)

`configs/decoding.yaml`: temperature 0, top_p 1, seed 0, max_tokens 4096 (normalizer
2048), timeout 600 s, 16 workers, one infrastructure retry. Model-specific extras
(`extra_body`) live in each YAML and are recorded per row fingerprint.

## Optional

`command_r7b_arabic.yaml` is inactive: non-commercial licence and an unverified
vLLM tool parser. Enable only after checking both and logging the decision.
`mock_model.yaml` is a test double for `tests/mock_openai_server.py`; never use it
in a paper run.
