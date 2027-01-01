# Providers

`--provider` selects the model backend (default `ollama`). All adapters
implement `BaseProvider.chat()` (`src/atlas/providers/base.py`); multi-turn
conversations go through `chat_messages()`.

| Provider | What it talks to | Auth |
|---|---|---|
| `ollama` | Local Ollama (`http://localhost:11434`) | none; `atlas models` lists installed models |
| `openai` | OpenAI chat completions | `OPENAI_API_KEY` or `--api-key` |
| `openrouter` | OpenRouter (OpenAI-compatible) | `OPENAI_API_KEY` / `--api-key`, `--api-base` |
| `cheaper-inference` | Cheaper Inference Chat Completions | `CHEAPER_INFERENCE_API_KEY` or `--api-key` |
| `freeai` | FreeAI Chat Completions | `FREEAI_API_KEY` or `--api-key` |
| `lmstudio` | LM Studio (`http://localhost:1234/v1`) | none typically |
| `vllm` | vLLM (`http://localhost:8000/v1`) | none typically |
| `llama-cpp` | llama.cpp server (`http://localhost:8080/v1`) | none typically |
| `openai-compatible` | Any OpenAI-compatible endpoint | `--api-base` + `--api-key` |
| `anthropic` | Anthropic Messages API (native) | `ANTHROPIC_API_KEY` |
| `gemini` | Google Gemini (native) | `GEMINI_API_KEY` |
| `dummy` | Deterministic no-call provider (tests/smoke) | none |

```bash
atlas run -m qwen3.5:2b --provider ollama
atlas run -m gpt-4o-mini --provider openai
atlas run -m claude-sonnet-4-5 --provider anthropic
atlas run -m gemini-2.5-flash --provider gemini
atlas run -m local-model --provider lmstudio --api-base http://localhost:1234/v1
atlas run -m dummy --provider dummy            # no calls, harness smoke test
```

## Hosted tool benchmarks

Set the selected provider's key in your environment. These two presets use
fixed URLs and reject conflicting `--api-base` values. Neither reads OpenAI or
OpenRouter credentials. `atlas models` uses the environment key.

```bash
atlas models --provider cheaper-inference
atlas run --provider cheaper-inference -m gpt-4.1-mini --case weather-single
atlas models --provider freeai
atlas run --provider freeai -m auto/coding:free --case weather-single
```

- [Cheaper Inference](https://www.cheaperinference.com/api-reference) bills
  for inference. Atlas lists text models with tool use and Chat Completions.
  It sends `x-ci-model-lock: 1` and `x-ci-techniques: off` to keep the requested
  model and disable optional optimizations. Responses can still be cached.
- [FreeAI](https://www.freeai.com/docs) discovery shows the available
  `auto/chat:free`, `auto/coding:free` and `auto/reasoning:free` routes. Results
  measure the route because the underlying model can change between calls.
  Atlas sends `temperature`, which some backends may ignore or reject.
  Tool requests can fail when no compatible backend is available.
  [Upstream providers may train on inputs](https://www.freeai.com/privacy).

Both services receive case text and tool definitions. Use synthetic data
and leave secrets out of the suite.

## Tool calling modes

- `--calling-mode native` (default): provider-native tool calls.
- `--calling-mode prompt`: tool schemas are injected as text and calls are
  parsed from JSON in the reply — useful for models without native
  function calling.

## Adding a provider

1. Implement `BaseProvider.chat()` returning `ChatResponse` (and
   `chat_messages()` / `list_models()` if supported).
2. Register it in `atlas/atlas_runner/providers.py` (`make_provider`) and
   add its name to `PROVIDER_CHOICES` in `atlas/atlas_cli/constants.py`.
