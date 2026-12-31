"""LangChain chat with Tubali.

Tested with:
  langchain-openai==0.3.19
  langchain-core==0.3.61

Start the server first:
  tubali serve model.gguf

Then run:
  pip install langchain-openai langchain-core
  python examples/langchain_chat.py
"""

import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="any",  # one model per server; the name is ignored
    base_url=os.environ.get("TUBALI_URL", "http://127.0.0.1:8080") + "/v1",
    api_key=os.environ.get("TUBALI_KEY", "none"),
    max_tokens=256,
    temperature=0.7,
)

messages = [
    SystemMessage(content="You are a concise technical assistant."),
    HumanMessage(content="In one sentence, explain what a mixture-of-experts model is."),
]

response = llm.invoke(messages)
print(response.content)

# Streaming
print("\nStreaming:")
for chunk in llm.stream(messages):
    print(chunk.content, end="", flush=True)
print()
