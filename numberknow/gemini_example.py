import google.generativeai as genai

# 设置你的Gemini API密钥
GEMINI_API_KEY = "sk-aMcgnYuRRPGgyUbi3Pm22QjxcTbvQpArfnnASPhA7HZDrRCo"  # 替换成你的sk-开头的密钥

def setup_gemini():
    """设置Gemini API"""
    genai.configure(api_key=GEMINI_API_KEY)
    
    # 列出可用模型
    for model in genai.list_models():
        if 'generateContent' in model.supported_generation_methods:
            print(f"可用模型: {model.name}")

def chat_with_gemini():
    """与Gemini聊天"""
    # 选择模型
    model = genai.GenerativeModel('gemini-pro')
    
    # 开始聊天
    response = model.generate_content("你好，请介绍一下你自己")
    print(f"Gemini回复: {response.text}")

if __name__ == "__main__":
    try:
        setup_gemini()
        chat_with_gemini()
    except Exception as e:
        print(f"错误: {e}")
        print("请检查API密钥是否正确")