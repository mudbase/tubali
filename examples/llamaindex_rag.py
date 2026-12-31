"""LlamaIndex RAG with Tubali (chat + embeddings).

Tested with:
  llama-index-core==0.12.35
  llama-index-llms-openai==0.4.7
  llama-index-embeddings-openai==0.3.1

Start the server with a model that has an embedding head:
  tubali serve model.gguf

Then run:
  pip install llama-index-core llama-index-llms-openai llama-index-embeddings-openai
  python examples/llamaindex_rag.py
"""

import os

from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.schema import Document
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

base_url = os.environ.get("TUBALI_URL", "http://127.0.0.1:8080") + "/v1"
api_key = os.environ.get("TUBALI_KEY", "none")

# Point both the LLM and the embedding model at Tubali.
Settings.llm = OpenAI(
    model="any",
    api_base=base_url,
    api_key=api_key,
    max_tokens=256,
    temperature=0.3,
)

Settings.embed_model = OpenAIEmbedding(
    model="any",
    api_base=base_url,
    api_key=api_key,
)

# A small in-memory document set.
documents = [
    Document(text="Tubali runs mixture-of-experts models on CPU servers within a hard memory budget. Expert weights that do not fit are streamed from the SSD on demand."),
    Document(text="The --budget flag sets the total memory ceiling for weights, the KV cache, the expert cache and process overhead. For example: tubali serve model.gguf --budget 8G"),
    Document(text="Tubali exposes an OpenAI-compatible API, so any client that speaks the OpenAI protocol works against it without changes."),
    Document(text="The server uses speculative decoding by default: it guesses several tokens ahead and verifies them in one step, which speeds up generation on CPU."),
]

# Build an in-memory vector index from the documents.
index = VectorStoreIndex.from_documents(documents)
query_engine = index.as_query_engine()

question = "How does Tubali handle models that are larger than available RAM?"
print(f"Question: {question}\n")
response = query_engine.query(question)
print(f"Answer: {response}")
