import requests
from bs4 import BeautifulSoup

url = "https://ithelp.ithome.com.tw/users/20121763/ironman/6145"
headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
}

response = requests.get(url, headers=headers)
print(f"Status code: {response.status_code}")
print(f"URL: {response.url}")

soup = BeautifulSoup(response.text, 'html.parser')

# 嘗試找到文章連結
print("\n=== 尋找文章連結 ===")

# 方法1: 尋找所有的 a 標籤中包含 articles 的
article_links = soup.find_all('a', href=lambda x: x and '/articles/' in x)
print(f"找到 {len(article_links)} 個文章連結")

for i, link in enumerate(article_links[:5]):  # 只顯示前5個
    print(f"{i+1}. {link.get('href')} - {link.text.strip()}")

# 保存網頁內容以便檢查
with open('page_content.html', 'w', encoding='utf-8') as f:
    f.write(response.text)
    
print("\n網頁內容已保存到 page_content.html")