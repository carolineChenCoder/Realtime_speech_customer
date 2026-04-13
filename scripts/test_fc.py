from openai import OpenAI
import json

# ==================== 配置部分 ====================
client = OpenAI(
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",   # 改成你的 vLLM / Ollama / API 地址
    api_key="sk-d94724b269264d499ef6c479d720e6f7"                        # 如果是本地通常填 EMPTY
)

model_name = "qwen3-omni-flash"   # 或你部署时的模型名

# ==================== 定义工具 ====================
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "获取指定城市的当前天气",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "城市名称，例如：台北、New York"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "温度单位"
                    }
                },
                "required": ["location"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "在互联网上搜索信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索关键词"
                    }
                },
                "required": ["query"]
            }
        }
    }
]

# ==================== 模拟工具执行函数 ====================
def get_current_weather(location: str, unit: str = "celsius"):
    """模拟天气函数"""
    print(f"正在查询 {location} 的天气...")
    return {
        "location": location,
        "temperature": 28 if "台北" in location else 15,
        "unit": unit,
        "condition": "晴朗" if "台北" in location else "多云"
    }

def search_web(query: str):
    """模拟搜索函数"""
    print(f"正在搜索: {query}")
    return f"关于 '{query}' 的搜索结果：这里是模拟的内容..."

tool_map = {
    "get_current_weather": get_current_weather,
    "search_web": search_web
}

# ==================== 主循环（支持多轮 tool calling） ====================
messages = [
    {"role": "system", "content": "你是一个有帮助的智能助手。当需要使用工具时，请直接调用工具，不要说多余的话。"},
    {"role": "user", "content": "台北现在的天气怎么样？"}
]

max_rounds = 5
for round in range(max_rounds):
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        tools=tools,
        tool_choice="auto",        # 让模型自动决定是否调用工具
        temperature=0.7,
        max_tokens=1024
    )

    message = response.choices[0].message
    messages.append(message)      # 把模型回复加入上下文

    # 如果模型没有调用工具，直接输出回答
    if not message.tool_calls:
        print("助手回答：", message.content)
        break

    # 处理工具调用
    for tool_call in message.tool_calls:
        function_name = tool_call.function.name
        arguments = json.loads(tool_call.function.arguments)
        
        print(f"模型决定调用工具: {function_name}({arguments})")
        
        # 执行工具
        if function_name in tool_map:
            result = tool_map[function_name](**arguments)
            tool_result = {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": function_name,
                "content": json.dumps(result, ensure_ascii=False)
            }
            messages.append(tool_result)
        else:
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": function_name,
                "content": "工具不存在"
            })

    print(f"第 {round+1} 轮完成\n")