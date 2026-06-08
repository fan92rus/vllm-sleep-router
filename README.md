# pi-code

**pi** extension that registers the homeserver's vLLM Router as a model provider.

Allows pi to use self-hosted LLMs (Qwen3.6-35B, Gemma-4-31B) through the
vLLM Sleep Router at `http://192.168.1.96:5050`.

## Setup

Requires the vLLM Router to be running on the homeserver (`192.168.1.96`).
See [`../notes/vllm-sleep-router.md`](../notes/vllm-sleep-router.md) for setup.

No API key or dependencies needed.

## Usage

```bash
# Launch pi with the extension
pi -e ./pi-code

# Select a model
/model pi-code/qwen36-35b
/model pi-code/gemma-4-31b
```

Both models share GPU time automatically via vLLM sleep mode.
Switching between them adds ~5-15s latency for the wake-up cycle.

## Models

| Model ID | Name | Context | Max Tokens | Notes |
|----------|------|---------|------------|-------|
| `qwen36-35b` | Qwen3.6-35B-A3B (MoE AWQ 4-bit) | 131072 | 8192 | TP=2, large, good for complex tasks |
| `gemma-4-31b` | Gemma-4-31B-it (AWQ 4-bit) | 8192 | 8192 | TP=2, fast, good for simple tasks |

## Files

- `extension.ts` — pi extension definition
- `package.json` — package metadata
- `README.md` — this file
