from openai import OpenAI

client = OpenAI(
    api_key="any",
    base_url="https://u859653-bae3-2ff64ff0.westd.seetacloud.com:8443/v1"
)

response = client.chat.completions.create(
    model="Qwen3-Omni-30B",
    messages=[{"role": "user", "content": "你好"}]
)
print(response.choices[0].message.content)