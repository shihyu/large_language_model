import requests
from bs4 import BeautifulSoup
import os
import re
import time
from urllib.parse import urljoin, urlparse
import html2text
import markdown
from pathlib import Path

class IronmanArticleConverter:
    def __init__(self):
        self.base_url = "https://ithelp.ithome.com.tw"
        self.series_url = "https://ithelp.ithome.com.tw/users/20121763/ironman/6145"
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        self.session = requests.Session()
        self.session.headers.update(self.headers)
        
    def get_article_list(self, start_day=1, end_day=33):
        """獲取文章列表"""
        print(f"正在獲取 Day{start_day} 到 Day{end_day} 的文章列表...")
        
        articles = []
        page = 1
        found_days = set()
        
        while len(found_days) < (end_day - start_day + 1) and page <= 10:
            url = f"{self.series_url}?page={page}"
            print(f"正在爬取第 {page} 頁: {url}")
            response = self.session.get(url)
            
            if response.status_code != 200:
                print(f"獲取頁面失敗: {response.status_code}")
                break
                
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # 找到所有包含 /articles/ 的連結
            article_links = soup.find_all('a', href=lambda x: x and '/articles/' in x)
            
            if not article_links:
                print(f"第 {page} 頁沒有找到文章連結")
                break
            
            page_has_articles = False
            for link in article_links:
                title = link.text.strip()
                if not title:
                    continue
                    
                # 尋找 Day 數字
                day_match = re.search(r'Day\s*(\d+)', title, re.IGNORECASE)
                
                if day_match:
                    day_num = int(day_match.group(1))
                    if start_day <= day_num <= end_day and day_num not in found_days:
                        article_url = urljoin(self.base_url, link['href'])
                        articles.append({
                            'day': day_num,
                            'title': title,
                            'url': article_url
                        })
                        found_days.add(day_num)
                        page_has_articles = True
                        print(f"找到: Day {day_num} - {title}")
            
            if not page_has_articles and page > 1:
                # 如果這一頁沒有找到新文章，可能已經到底了
                print(f"第 {page} 頁沒有新文章，停止爬取")
                break
            
            page += 1
            time.sleep(1)
        
        articles.sort(key=lambda x: x['day'])
        print(f"總共找到 {len(articles)} 篇文章")
        return articles
    
    def download_image(self, img_url, day_num, img_index):
        """下載圖片"""
        try:
            response = self.session.get(img_url, timeout=10)
            if response.status_code == 200:
                ext = os.path.splitext(urlparse(img_url).path)[1] or '.jpg'
                filename = f"day{day_num:02d}_img{img_index:02d}{ext}"
                filepath = f"images/{filename}"
                
                with open(filepath, 'wb') as f:
                    f.write(response.content)
                
                return filename
        except Exception as e:
            print(f"下載圖片失敗: {img_url} - {e}")
        return None
    
    def convert_to_markdown(self, article):
        """將文章轉換為 Markdown"""
        print(f"處理: {article['title']}")
        
        response = self.session.get(article['url'])
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # 找到文章內容 - 嘗試多個選擇器
        content_div = soup.select_one('.qa-markdown') or soup.select_one('.markdown__style') or soup.select_one('.ir-article-content')
        
        if not content_div:
            print(f"無法找到文章內容: {article['title']}")
            return None
        
        # 處理圖片
        img_index = 1
        for img in content_div.find_all('img'):
            img_url = img.get('src', '')
            if img_url:
                if not img_url.startswith('http'):
                    img_url = urljoin(self.base_url, img_url)
                
                # 下載圖片
                filename = self.download_image(img_url, article['day'], img_index)
                if filename:
                    # 替換圖片路徑
                    img['src'] = f"../images/{filename}"
                    img_index += 1
        
        # 轉換為 Markdown
        h = html2text.HTML2Text()
        h.ignore_links = False
        h.body_width = 0
        
        markdown_content = f"# {article['title']}\n\n"
        markdown_content += f"原文連結: [{article['url']}]({article['url']})\n\n"
        markdown_content += "---\n\n"
        markdown_content += h.handle(str(content_div))
        
        return markdown_content
    
    def markdown_to_html(self, markdown_file):
        """將 Markdown 轉換為 HTML"""
        with open(markdown_file, 'r', encoding='utf-8') as f:
            md_content = f.read()
        
        # 使用 markdown 庫轉換
        html_content = markdown.markdown(
            md_content,
            extensions=['extra', 'codehilite', 'toc']
        )
        
        # 建立完整的 HTML 文件
        html_template = f"""<!DOCTYPE html>
<html lang="zh-TW">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{Path(markdown_file).stem}</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
            line-height: 1.6;
            max-width: 900px;
            margin: 0 auto;
            padding: 20px;
            color: #333;
        }}
        img {{
            max-width: 100%;
            height: auto;
            display: block;
            margin: 20px auto;
        }}
        pre {{
            background-color: #f6f8fa;
            padding: 16px;
            overflow: auto;
            border-radius: 6px;
        }}
        code {{
            background-color: #f6f8fa;
            padding: 2px 4px;
            border-radius: 3px;
        }}
        blockquote {{
            border-left: 4px solid #dfe2e5;
            padding-left: 16px;
            margin-left: 0;
            color: #6a737d;
        }}
        h1, h2, h3 {{
            margin-top: 24px;
            margin-bottom: 16px;
        }}
        hr {{
            border: none;
            border-top: 1px solid #e1e4e8;
            margin: 24px 0;
        }}
    </style>
</head>
<body>
    {html_content}
</body>
</html>"""
        
        return html_template
    
    def run(self):
        """執行主程序"""
        # 獲取文章列表
        articles = self.get_article_list(1, 33)
        print(f"\n總共找到 {len(articles)} 篇文章")
        
        # 處理每篇文章
        for article in articles:
            # 轉換為 Markdown
            markdown_content = self.convert_to_markdown(article)
            
            if markdown_content:
                # 儲存 Markdown
                md_filename = f"markdown/day{article['day']:02d}.md"
                with open(md_filename, 'w', encoding='utf-8') as f:
                    f.write(markdown_content)
                print(f"已儲存 Markdown: {md_filename}")
                
                # 轉換為 HTML
                html_content = self.markdown_to_html(md_filename)
                html_filename = f"html/day{article['day']:02d}.html"
                with open(html_filename, 'w', encoding='utf-8') as f:
                    f.write(html_content)
                print(f"已儲存 HTML: {html_filename}")
            
            time.sleep(1)  # 避免請求過快
        
        print("\n轉換完成!")
        self.verify_results()
    
    def verify_results(self):
        """驗證結果"""
        print("\n=== 驗證結果 ===")
        
        # 檢查 Markdown 文件
        md_files = list(Path('markdown').glob('*.md'))
        print(f"Markdown 文件數量: {len(md_files)}")
        
        # 檢查 HTML 文件
        html_files = list(Path('html').glob('*.html'))
        print(f"HTML 文件數量: {len(html_files)}")
        
        # 檢查圖片
        img_files = list(Path('images').glob('*'))
        print(f"圖片數量: {len(img_files)}")
        
        # 驗證每個文件
        for i in range(1, 34):
            md_file = Path(f'markdown/day{i:02d}.md')
            html_file = Path(f'html/day{i:02d}.html')
            
            if md_file.exists() and html_file.exists():
                md_size = md_file.stat().st_size
                html_size = html_file.stat().st_size
                print(f"Day{i:02d}: MD={md_size}bytes, HTML={html_size}bytes ✓")
            else:
                if not md_file.exists():
                    print(f"Day{i:02d}: 缺少 Markdown 文件 ✗")
                if not html_file.exists():
                    print(f"Day{i:02d}: 缺少 HTML 文件 ✗")

if __name__ == "__main__":
    converter = IronmanArticleConverter()
    converter.run()