"""Reranking documents against a query with Tubali.

Start the server with a reranker model (or any chat model, which uses a yes/no prompt):
  tubali serve reranker.gguf

Then run:
  pip install requests
  python examples/rerank.py

The endpoint returns the documents sorted by relevance score, best first.
"""

import os

import requests

base_url = os.environ.get("TUBALI_URL", "http://127.0.0.1:8080")
api_key = os.environ.get("TUBALI_KEY", "none")

query = "How does Tubali limit memory use?"

documents = [
    "Tubali sets a hard memory budget with --budget. The kernel enforces it with MemoryMax in the systemd unit.",
    "The Raspberry Pi 5 ships with up to 16 GB of LPDDR4X RAM.",
    "Expert weights that do not fit in the budget are streamed from the SSD on demand.",
    "Rust's borrow checker ensures memory is freed as soon as it goes out of scope.",
    "The budget covers weights, the KV cache, the expert cache and process overhead together.",
]

response = requests.post(
    f"{base_url}/v1/rerank",
    headers={"Authorization": f"Bearer {api_key}"},
    json={
        "query": query,
        "documents": documents,
        "top_n": 3,
        "return_documents": True,
    },
    timeout=60,
)
response.raise_for_status()
data = response.json()

print(f"Query: {query}\n")
print("Top results:")
for item in data["results"]:
    score = item["relevance_score"]
    text = item.get("document", {}).get("text", documents[item["index"]])
    print(f"  [{score:.4f}] {text}")
