from ollama import Client

client = Client(host="http://localhost:11434")
reply = client.chat(
    model="qwen3:8b",
    think=False,
    options={"temperature": 0},
    messages=[{
        "role": "user",
        "content": "Explain why a gate with too many PCs can overfit MoEPRS.",
    }],
)
print(reply.message.content)

