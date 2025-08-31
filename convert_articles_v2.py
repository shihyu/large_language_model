#!/usr/bin/env python3
import requests
from bs4 import BeautifulSoup
import os
import re
import time
from urllib.parse import urljoin, urlparse
import html2text
import markdown
from pathlib import Path
import json

class IronmanArticleConverter:
    def __init__(self):
        self.base_url = "https://ithelp.ithome.com.tw"
        self.series_url = "https://ithelp.ithome.com.tw/users/20121763/ironman/6145"
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        }
        self.session = requests.Session()
        self.session.headers.update(self.headers)
        
        # 建立目錄
        os.makedirs('images', exist_ok=True)
        os.makedirs('markdown', exist_ok=True)
        os.makedirs('html', exist_ok=True)
        
    def get_all_article_urls(self):
        """獲取所有文章URL (Day 1-33)"""
        print("正在獲取文章列表...")
        articles = []
        
        for page in range(1, 5):  # 最多爬4頁
            url = f"{self.series_url}?page={page}"
            print(f"爬取第 {page} 頁...")
            
            try:
                response = self.session.get(url, timeout=30)
                if response.status_code != 200:
                    print(f"頁面獲取失敗: {response.status_code}")
                    continue
                    
                soup = BeautifulSoup(response.text, 'html.parser')
                
                # 找出所有文章連結
                links = soup.find_all('a', href=lambda x: x and '/articles/' in x)
                
                for link in links:
                    title = link.text.strip()
                    if not title:
                        continue
                    
                    # 檢查是否為 Day X 的文章
                    day_match = re.search(r'Day\s*(\d+)', title, re.IGNORECASE)
                    if day_match:
                        day = int(day_match.group(1))
                        if 1 <= day <= 33:
                            url = urljoin(self.base_url, link['href'])
                            articles.append({
                                'day': day,
                                'title': title,
                                'url': url
                            })
                            print(f"  找到: Day {day} - {title}")
                
                time.sleep(1)  # 避免過快請求
                
            except Exception as e:
                print(f"爬取第 {page} 頁時發生錯誤: {e}")
                continue
        
        # 按 Day 排序並去重
        seen_days = set()
        unique_articles = []
        for article in sorted(articles, key=lambda x: x['day']):
            if article['day'] not in seen_days:
                seen_days.add(article['day'])
                unique_articles.append(article)
        
        print(f"\n共找到 {len(unique_articles)} 篇文章")
        return unique_articles
    
    def download_image(self, img_url, day, index):
        """下載圖片並返回本地路徑"""
        try:
            if not img_url.startswith('http'):
                img_url = urljoin(self.base_url, img_url)
            
            response = self.session.get(img_url, timeout=30)
            if response.status_code == 200:
                # 獲取副檔名
                ext = os.path.splitext(urlparse(img_url).path)[1]
                if not ext:
                    ext = '.jpg'
                
                filename = f"day{day:02d}_img{index:02d}{ext}"
                filepath = os.path.join('images', filename)
                
                with open(filepath, 'wb') as f:
                    f.write(response.content)
                
                print(f"    下載圖片: {filename}")
                return f"../images/{filename}"
                
        except Exception as e:
            print(f"    圖片下載失敗: {e}")
        
        return img_url  # 如果下載失敗，返回原始URL
    
    def article_to_markdown(self, article):
        """將單篇文章轉換為 Markdown"""
        try:
            print(f"\n處理 Day {article['day']}: {article['title']}")
            
            response = self.session.get(article['url'], timeout=30)
            if response.status_code != 200:
                print(f"  無法獲取文章內容: {response.status_code}")
                return None
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # 嘗試多個可能的內容選擇器
            content = None
            selectors = ['.qa-markdown', '.markdown__style', '.ir-article-content', '.article-content']
            
            for selector in selectors:
                content = soup.select_one(selector)
                if content:
                    break
            
            if not content:
                print(f"  找不到文章內容")
                return None
            
            # 處理圖片
            img_index = 1
            for img in content.find_all('img'):
                src = img.get('src', '')
                if src:
                    new_src = self.download_image(src, article['day'], img_index)
                    img['src'] = new_src
                    img_index += 1
            
            # 轉換為 Markdown
            h = html2text.HTML2Text()
            h.body_width = 0  # 不限制行寬
            h.ignore_links = False
            
            # 建立 Markdown 內容
            md_content = f"# {article['title']}\n\n"
            md_content += f"[原文連結]({article['url']})\n\n"
            md_content += "---\n\n"
            md_content += h.handle(str(content))
            
            return md_content
            
        except Exception as e:
            print(f"  處理文章時發生錯誤: {e}")
            return None
    
    def markdown_to_html(self, md_content, title):
        """將 Markdown 轉換為 HTML"""
        # 使用 markdown 庫轉換
        html_body = markdown.markdown(
            md_content,
            extensions=['extra', 'codehilite', 'toc', 'tables']
        )
        
        # HTML 模板
        html_template = f"""<!DOCTYPE html>
<html lang="zh-TW">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 900px;
            margin: 0 auto;
            padding: 20px;
            background: #f5f5f5;
        }}
        article {{
            background: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #2c3e50;
            border-bottom: 2px solid #3498db;
            padding-bottom: 10px;
        }}
        h2, h3 {{
            color: #34495e;
            margin-top: 30px;
        }}
        img {{
            max-width: 100%;
            height: auto;
            display: block;
            margin: 20px auto;
            border-radius: 4px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }}
        pre {{
            background: #282c34;
            color: #abb2bf;
            padding: 15px;
            border-radius: 5px;
            overflow-x: auto;
        }}
        code {{
            background: #f1f1f1;
            padding: 2px 5px;
            border-radius: 3px;
            font-family: 'Courier New', monospace;
        }}
        pre code {{
            background: none;
            padding: 0;
        }}
        blockquote {{
            border-left: 4px solid #3498db;
            margin: 20px 0;
            padding-left: 20px;
            color: #666;
            font-style: italic;
        }}
        table {{
            border-collapse: collapse;
            width: 100%;
            margin: 20px 0;
        }}
        th, td {{
            border: 1px solid #ddd;
            padding: 12px;
            text-align: left;
        }}
        th {{
            background: #3498db;
            color: white;
        }}
        tr:nth-child(even) {{
            background: #f9f9f9;
        }}
        a {{
            color: #3498db;
            text-decoration: none;
        }}
        a:hover {{
            text-decoration: underline;
        }}
        hr {{
            border: none;
            border-top: 1px solid #e1e4e8;
            margin: 30px 0;
        }}
    </style>
</head>
<body>
    <article>
        {html_body}
    </article>
</body>
</html>"""
        
        return html_template
    
    def run(self):
        """執行主程序"""
        # 1. 獲取文章列表
        articles = self.get_all_article_urls()
        
        if not articles:
            print("沒有找到任何文章")
            return
        
        # 儲存文章列表
        with open('articles_list.json', 'w', encoding='utf-8') as f:
            json.dump(articles, f, ensure_ascii=False, indent=2)
        print(f"\n文章列表已儲存到 articles_list.json")
        
        # 2. 處理每篇文章
        success_count = 0
        for article in articles:
            # 轉換為 Markdown
            md_content = self.article_to_markdown(article)
            
            if md_content:
                # 儲存 Markdown
                md_path = f"markdown/day{article['day']:02d}.md"
                with open(md_path, 'w', encoding='utf-8') as f:
                    f.write(md_content)
                print(f"  ✓ Markdown 已儲存: {md_path}")
                
                # 轉換為 HTML
                html_content = self.markdown_to_html(md_content, article['title'])
                html_path = f"html/day{article['day']:02d}.html"
                with open(html_path, 'w', encoding='utf-8') as f:
                    f.write(html_content)
                print(f"  ✓ HTML 已儲存: {html_path}")
                
                success_count += 1
            
            # 避免過快請求
            time.sleep(2)
        
        # 3. 驗證結果
        print("\n" + "="*50)
        print("轉換完成！驗證結果：")
        print("="*50)
        
        md_files = list(Path('markdown').glob('*.md'))
        html_files = list(Path('html').glob('*.html'))
        img_files = list(Path('images').glob('*'))
        
        print(f"成功處理: {success_count}/{len(articles)} 篇文章")
        print(f"Markdown 文件: {len(md_files)} 個")
        print(f"HTML 文件: {len(html_files)} 個")
        print(f"圖片文件: {len(img_files)} 個")
        
        # 檢查缺失的文章
        missing_days = []
        for day in range(1, 34):
            md_file = Path(f'markdown/day{day:02d}.md')
            if not md_file.exists():
                missing_days.append(day)
        
        if missing_days:
            print(f"\n缺失的文章 (Day): {missing_days}")
        else:
            print("\n所有 Day 1-33 的文章都已成功轉換！")

if __name__ == "__main__":
    converter = IronmanArticleConverter()
    converter.run()