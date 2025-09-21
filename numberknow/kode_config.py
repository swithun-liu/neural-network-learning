import requests
import json

def call_chatai_api(messages, model="claude-3-5-sonnet-20240620"):
    """调用ChatAI API的通用函数"""
    Baseurl = "https://www.chataiapi.com/v1"
    Skey = "sk-aMcgnYuRRPGgyUbi3Pm22QjxcTbvQpArfnnASPhA7HZDrRCo"
    
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "stream": False
    })
    
    url = Baseurl + "/v1/chat/completions"
    headers = {
        'Accept': 'application/json',
        'Authorization': f'Bearer {Skey}',
        'Content-Type': 'application/json'
    }

    try:
        response = requests.post(url, headers=headers, data=payload, timeout=30)
        
        if response.status_code == 200:
            data = response.json()
            return data['choices'][0]['message']['content']
        else:
            return f"API请求失败: {response.status_code}"
            
    except Exception as e:
        return f"错误: {e}"

# 示例使用
def test_kode_integration():
    """测试Kode集成"""
    messages = [
        {"role": "user", "content": "你好，请帮我写一个Python函数来计算斐波那契数列"}
    ]
    
    response = call_chatai_api(messages)
    print("AI回复:")
    print(response)

if __name__ == "__main__":
    test_kode_integration()