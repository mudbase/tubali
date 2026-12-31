# Examples

All Python examples need `pip install openai` (and `pip install requests` for `rerank.py`).
Start the server first: `tubali serve model.gguf`

| File | What it shows |
|---|---|
| `server.toml` | A server shared by two customers with different weights and limits |
| `chat.mjs` | Stream a chat reply and read your own usage with the TypeScript SDK |
| `openai_client.py` | The official OpenAI Python client pointed at Tubali (chat) |
| `tool_calls.py` | Tool calls: `tools` and `tool_choice`, then sending the tool result back |
| `json_output.py` | Structured JSON output with `response_format` and `json_schema` |
| `embeddings.py` | Embeddings via `/v1/embeddings` and a simple cosine similarity check |
| `rerank.py` | Reranking documents against a query via `/v1/rerank` |

Set `TUBALI_URL` and `TUBALI_KEY` to point at a remote server:

```sh
export TUBALI_URL=https://your-server:8080
export TUBALI_KEY=tbl_...
python examples/tool_calls.py
```

Building an app around it? [Mudbase Studio](https://studio.mudbase.dev/?utm_source=github&utm_medium=oss&utm_campaign=tubali-examples) builds the app from a description, with its backend on [Mudbase](https://www.mudbase.dev/?utm_source=github&utm_medium=oss&utm_campaign=tubali-examples); its AI calls can go to your Tubali server through the SDK.
