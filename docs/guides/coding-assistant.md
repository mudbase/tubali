# Tubali as a local coding assistant

Tubali serves an OpenAI-compatible API, so any coding assistant that can point at a custom base URL works against it. This guide covers two: **Continue** (VS Code extension) and **Aider** (terminal).

## Choosing a model

For coding on a CPU server, a 4-bit quantised model in the 4B to 8B range gives a good speed/quality tradeoff. Good starting points:

| Model | Command |
|---|---|
| Qwen3-4B (fast, tool calls) | `tubali serve Qwen/Qwen3-4B-GGUF:Q4_K_M` |
| Qwen3-8B (better reasoning) | `tubali serve Qwen/Qwen3-8B-GGUF:Q4_K_M` |
| DeepSeek-Coder-V2-Lite | `tubali serve deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct-GGUF:Q4_K_M` |

For a 30B mixture-of-experts model that streams experts from an NVMe SSD (a Pi 5 with an M.2 HAT, or any server with a fast SSD):

```sh
tubali serve Qwen/Qwen3-30B-A3B-GGUF:Q4_K_M --budget 8G
```

The first run downloads the model from Hugging Face into `~/.cache/tubali/`; later runs work offline.

## Continue (VS Code)

[Continue](https://continue.dev/) is an open-source VS Code extension for in-editor chat, inline edits and autocomplete.

**Install Continue** from the VS Code Extensions panel (`Ctrl+Shift+X`, search "Continue").

**Point it at Tubali.** Open `~/.continue/config.json` (or use the gear icon in the Continue sidebar) and add a provider:

```json
{
  "models": [
    {
      "title": "Tubali (local)",
      "provider": "openai",
      "model": "any",
      "apiBase": "http://127.0.0.1:8080/v1",
      "apiKey": "none"
    }
  ],
  "tabAutocompleteModel": {
    "title": "Tubali autocomplete",
    "provider": "openai",
    "model": "any",
    "apiBase": "http://127.0.0.1:8080/v1",
    "apiKey": "none"
  }
}
```

If Tubali is on a remote machine, replace `127.0.0.1:8080` with the host and port, and set `apiKey` to your Tubali key.

**Use it.** Open any file, select some code and press `Ctrl+L` to open the chat with that context, or `Ctrl+I` for an inline edit. The model on a CPU server will be slower than a GPU, so autocomplete works best with short completions.

**What works and what does not (tested with Qwen3-4B on a 32-core x86 server):**

| Feature | Status |
|---|---|
| Chat (explain, review, ask questions) | Works |
| Inline edits (`/edit`) | Works |
| Tab autocomplete | Works but slow on CPU (1 to 3 s per suggestion) |
| Tool calls via chat | Works with Qwen3 and other tool-call models |
| Context from multiple files | Works |
| Vision (image input) | Not supported by Tubali yet |

## Aider (terminal)

[Aider](https://aider.chat/) is a terminal assistant that edits files directly and commits the changes.

**Install Aider:**

```sh
pip install aider-chat
```

**Start a session against Tubali:**

```sh
export OPENAI_API_BASE=http://127.0.0.1:8080/v1
export OPENAI_API_KEY=none
aider --model openai/any --no-auto-commits
```

`--no-auto-commits` is optional; remove it if you want Aider to commit each change automatically.

**What works and what does not (tested with Qwen3-8B):**

| Feature | Status |
|---|---|
| Chat and explanation | Works |
| Whole-file edits (architect mode) | Works |
| Diff-style edits (editor mode) | Works with Qwen3-8B; smaller models sometimes produce malformed diffs |
| Multi-file edits | Works |
| Repository map | Works |
| Voice input | Not tested |

## Tips for CPU servers

- **Context length**: keep `--max-context` at 4096 or below for speed; long contexts fill the KV cache and slow down generation on CPU.
- **Concurrency**: if you share the server between multiple users, `--max-running 4` avoids contention.
- **Thinking models**: Qwen3 models support `--think` for chain-of-thought reasoning. Aider and Continue both send the full response, so the thinking output appears inline; some versions may show it as part of the assistant message.
- **Streaming**: both Continue and Aider use streaming by default, which makes the experience feel faster on a slow CPU even before the first full token arrives.

## Share your experience

If you run a setup that works well (a specific model, assistant, hardware combination), please post it in [discussions](https://github.com/mudbase/tubali/discussions) or open a PR to extend this guide.
