import base64
from openai import OpenAI

client = OpenAI(
    api_key="sk-36a16ddeaf614f4994cf91f5b3b2dfbe",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

def encode_audio(file_path):
    with open(file_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def recognize_intent(audio_path):
    audio_base64 = encode_audio(audio_path)

    prompt = """
你是一个语音客服意图识别系统。
请根据用户语音内容，输出一个简短的意图标签（intent），不要解释。

示例：
订房 → book_hotel
取消订单 → cancel_order
问天气 → ask_weather
投诉 → complaint
"""

    response = client.chat.completions.create(
        model="qwen3.5-omni-flash",
        messages=[
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": audio_base64,
                            "format": "wav"
                        }
                    }
                ]
            }
        ]
    )

    return response.choices[0].message.content


if __name__ == "__main__":
    audio_file = "test.wav"  # 替换你的音频
    intent = recognize_intent(audio_file)
    print("识别意图:", intent)
