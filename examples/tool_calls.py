"""Tool calls (function calling) with Tubali.

Start the server first:
  tubali serve model.gguf

Then run:
  pip install openai
  python examples/tool_calls.py
"""

import json
import os

from openai import OpenAI

client = OpenAI(
    base_url=os.environ.get("TUBALI_URL", "http://127.0.0.1:8080") + "/v1",
    api_key=os.environ.get("TUBALI_KEY", "none"),
)

# 1. Define a tool the model can call.
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Return the current weather for a location.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City and country, e.g. 'Lagos, Nigeria'",
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature unit.",
                    },
                },
                "required": ["location"],
            },
        },
    }
]


def call_weather_api(location: str, unit: str = "celsius") -> dict:
    """Stub that would call a real weather API."""
    return {"location": location, "temperature": 28, "unit": unit, "condition": "sunny"}


messages = [{"role": "user", "content": "What's the weather like in Lagos right now?"}]

# 2. First turn: the model decides to call a tool.
response = client.chat.completions.create(
    model="any",
    messages=messages,
    tools=tools,
    tool_choice="auto",
    max_tokens=256,
)

msg = response.choices[0].message
print("Model response:", msg.content or "(tool call requested)")

# 3. If the model requested a tool call, run the function and send the result back.
if msg.tool_calls:
    messages.append(msg)  # keep the assistant turn with its tool_calls

    for tool_call in msg.tool_calls:
        args = json.loads(tool_call.function.arguments)
        print(f"Calling {tool_call.function.name}({args})")
        result = call_weather_api(**args)

        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(result),
            }
        )

    # 4. Second turn: the model reads the tool result and writes its final answer.
    final = client.chat.completions.create(
        model="any",
        messages=messages,
        max_tokens=256,
    )
    print("Final answer:", final.choices[0].message.content)
else:
    print("Answer:", msg.content)
