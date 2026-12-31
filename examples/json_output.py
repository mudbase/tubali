"""Structured JSON output from Tubali.

Start the server first:
  tubali serve model.gguf

Then run:
  pip install openai
  python examples/json_output.py

The server enforces the schema; the reply is always valid JSON that matches it.
"""

import json
import os

from openai import OpenAI

client = OpenAI(
    base_url=os.environ.get("TUBALI_URL", "http://127.0.0.1:8080") + "/v1",
    api_key=os.environ.get("TUBALI_KEY", "none"),
)

# Schema for a short product review.
schema = {
    "name": "product_review",
    "schema": {
        "type": "object",
        "properties": {
            "product": {"type": "string"},
            "rating": {"type": "integer", "minimum": 1, "maximum": 5},
            "pros": {"type": "array", "items": {"type": "string"}},
            "cons": {"type": "array", "items": {"type": "string"}},
            "summary": {"type": "string"},
        },
        "required": ["product", "rating", "pros", "cons", "summary"],
        "additionalProperties": False,
    },
    "strict": True,
}

response = client.chat.completions.create(
    model="any",
    messages=[
        {
            "role": "user",
            "content": "Write a short review of the Raspberry Pi 5 as a home server.",
        }
    ],
    response_format={"type": "json_schema", "json_schema": schema},
    max_tokens=512,
)

raw = response.choices[0].message.content
review = json.loads(raw)

print(f"Product : {review['product']}")
print(f"Rating  : {review['rating']}/5")
print(f"Pros    : {', '.join(review['pros'])}")
print(f"Cons    : {', '.join(review['cons'])}")
print(f"Summary : {review['summary']}")
