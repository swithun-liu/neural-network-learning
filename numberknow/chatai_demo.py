import requests
import json

# 使用中转链接
Baseurl = "https://www.chataiapi.com/v1"
Skey = "sk-aMcgnYuRRPGgyUbi3Pm22QjxcTbvQpArfnnASPhA7HZDrRCo"  # 替换为你的令牌

def test_chatai_api():
    """测试ChatAI API连接"""
    payload = json.dumps({
        "model": "claude-3-5-sonnet-20240620",
        "messages": [
            {
                "role": "system",
                "content": "You are a helpful assistant."
            },
            {
                "role": "user",
                "content": "你好，请用一句话介绍一下你自己"
            }
        ]
    })
    
    url = Baseurl + "/chat/completions"
    headers = {
        'Accept': 'application/json',
        'Authorization': f'Bearer {Skey}',
        'User-Agent': 'Apifox/1.0.0 (https://apifox.com)',
        'Content-Type': 'application/json'
    }

    try:
        response = requests.post(url, headers=headers, data=payload, timeout=30)
        
        if response.status_code == 200:
            data = response.json()
            content = data['choices'][0]['message']['content']
            print(f"✅ API连接成功！")
            print(f"AI回复: {content}")
        else:
            print(f"❌ 请求失败，状态码: {response.status_code}")
            print(f"响应内容: {response.text}")
            
    except Exception as e:
        print(f"❌ 错误: {e}")

if __name__ == "__main__":
    print("正在测试ChatAI API连接...")
    test_chatai_api()