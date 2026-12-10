# LM Profile Pricing

Per-profile pricing, sorted by OpenRouter output token price ascending.
ChatGPT profiles use the user's ChatGPT subscription and have no per-token cost.

| Profile | Model | Input ($/M tok) | Output ($/M tok) |
|---------|-------|-----------------|------------------|
| `model-openrouter-openai-gpt-oss-20b.toml` | `openai/gpt-oss-20b` | 0.03 | 0.14 |
| `model-openrouter-openai-gpt-oss-20b_high.toml` | `openai/gpt-oss-20b` | 0.03 | 0.14 |
| `model-openrouter-openai-gpt-oss-120b_high.toml` | `openai/gpt-oss-120b` | 0.039 | 0.19 |
| `model-openrouter-qwen-qwen3-14b.toml` | `qwen/qwen3-14b` | 0.06 | 0.24 |
| `model-openrouter-google-gemma-4-26b-a4b_thinking.toml` | `google/gemma-4-26b-a4b-it` | 0.08 | 0.35 |
| `model-openrouter-google-gemma-4-31b_thinking.toml` | `google/gemma-4-31b-it` | 0.13 | 0.38 |
| `model-openrouter-qwen-qwen3.5-35b-a3b_thinking.toml` | `qwen/qwen3.5-35b-a3b` | 0.1625 | 1.30 |
| `model-openrouter-qwen-qwen3.5-27b_thinking.toml` | `qwen/qwen3.5-27b` | 0.195 | 1.56 |
| `model-chatgpt-gpt-6.2-sol_low.toml` | `chatgpt/gpt-6.2-sol` | subscription | subscription |
| `model-chatgpt-gpt-6.2-sol_medium.toml` | `chatgpt/gpt-6.2-sol` | subscription | subscription |
| `model-chatgpt-gpt-6.2-sol_high.toml` | `chatgpt/gpt-6.2-sol` | subscription | subscription |
| `model-chatgpt-gpt-6.2-sol_xhigh.toml` | `chatgpt/gpt-6.2-sol` | subscription | subscription |
| `model-chatgpt-gpt-6.2-sol_max.toml` | `chatgpt/gpt-6.2-sol` | subscription | subscription |
| `model-chatgpt-gpt-6.2-astra_low.toml` | `chatgpt/gpt-6.2-astra` | subscription | subscription |
| `model-chatgpt-gpt-6.2-astra_medium.toml` | `chatgpt/gpt-6.2-astra` | subscription | subscription |
| `model-chatgpt-gpt-6.2-astra_high.toml` | `chatgpt/gpt-6.2-astra` | subscription | subscription |
| `model-chatgpt-gpt-6.2-astra_xhigh.toml` | `chatgpt/gpt-6.2-astra` | subscription | subscription |
| `model-chatgpt-gpt-6.2-astra_max.toml` | `chatgpt/gpt-6.2-astra` | subscription | subscription |
| `model-local-gpt-oss-20b.toml` | `gpt-oss-20b` (local llama.cpp) | local | local |

Source: [openrouter.ai](https://openrouter.ai) model pages, fetched 2026-04-18.
Prices show OpenRouter's listed standard rate; the `provider = { sort = "price" }`
setting in profiles routes to the cheapest active provider at request time,
which may occasionally differ.
