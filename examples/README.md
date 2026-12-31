# Examples

- `server.toml`: a server shared by two customers with different weights and limits
- `chat.mjs`: stream a chat reply and read your own usage with the TypeScript SDK
- `openai_client.py`: the official OpenAI Python client pointed at Tubali (chat)
- `langchain_chat.py`: chat and streaming with LangChain (`pip install langchain-openai langchain-core`)
- `llamaindex_rag.py`: retrieval-augmented generation with LlamaIndex using Tubali for both chat and embeddings (`pip install llama-index-core llama-index-llms-openai llama-index-embeddings-openai`)

Building an app around it? [Mudbase Studio](https://studio.mudbase.dev/?utm_source=github&utm_medium=oss&utm_campaign=tubali-examples) builds the app from a description, with its backend on [Mudbase](https://www.mudbase.dev/?utm_source=github&utm_medium=oss&utm_campaign=tubali-examples); its AI calls can go to your Tubali server through the SDK.
