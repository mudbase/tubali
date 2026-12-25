"""Tubali speaks the OpenAI API, so the official client works unchanged.

  pip install openai
  TUBALI_KEY=tbl_... python examples/openai_client.py
"""
import os

from openai import OpenAI

client = OpenAI(base_url=os.environ.get("TUBALI_URL", "http://127.0.0.1:8080") + "/v1", api_key=os.environ.get("TUBALI_KEY", "none"))
stream = client.chat.completions.create(
    model="any",  # one model per server; the name is ignored
    messages=[{"role": "user", "content": "Give me three names for a bakery."}],
    max_tokens=120,
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
