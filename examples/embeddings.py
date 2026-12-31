"""Embeddings with Tubali.

Start the server with a model that has an embedding head (most instruct GGUFs do):
  tubali serve model.gguf

Then run:
  pip install openai
  python examples/embeddings.py

The server uses the model's last hidden state as the embedding vector.
"""

import os

from openai import OpenAI

client = OpenAI(
    base_url=os.environ.get("TUBALI_URL", "http://127.0.0.1:8080") + "/v1",
    api_key=os.environ.get("TUBALI_KEY", "none"),
)

texts = [
    "Mixture-of-experts models activate only a subset of their weights per token.",
    "Direct I/O bypasses the page cache and lets the application control buffering.",
    "Rust's ownership model eliminates a whole class of memory safety bugs.",
    "The Raspberry Pi 5 has a PCIe slot that can hold an NVMe SSD.",
]

response = client.embeddings.create(
    model="any",
    input=texts,
    encoding_format="float",
)

print(f"Received {len(response.data)} embedding(s), dimension {len(response.data[0].embedding)}")


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


# Print a simple similarity matrix.
vecs = [item.embedding for item in response.data]
short = [t[:48] + "..." for t in texts]
print()
print("Cosine similarity matrix:")
print(f"{'':50}", end="")
for t in short:
    print(f"  {t[:20]:20}", end="")
print()
for i, (label, va) in enumerate(zip(short, vecs)):
    print(f"{label:50}", end="")
    for vb in vecs:
        sim = cosine(va, vb)
        print(f"  {sim:+.3f}             ", end="")
    print()
