from openai import OpenAI

# 设置你的OpenAI API密钥
OPENAI_API_KEY = "sk-aMcgnYuRRPGgyUbi3Pm22QjxcTbvQpArfnnASPhA7HZDrRCo"

def test_openai_api():
    """测试OpenAI API连接"""
    client = OpenAI(api_key=OPENAI_API_KEY)
    
    try:
        # 发送简单的测试消息
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "user", "content": "你好，请用一句话介绍一下你自己"}
            ],
            max_tokens=50
        )
        
        message = response.choices[0].message.content
        print(f"✅ API连接成功！")
        print(f"GPT回复: {message}")
        print(f"使用token数: {response.usage.total_tokens}")
        
    except Exception as e:
        if "invalid_api_key" in str(e).lower() or "authentication" in str(e).lower():
            print("❌ API密钥无效，请检查密钥是否正确")
        elif "rate_limit" in str(e).lower():
            print("❌ 速率限制，请稍后再试")
        else:
            print(f"❌ 错误: {e}")

if __name__ == "__main__":
    print("正在测试OpenAI API连接...")
    test_openai_api()