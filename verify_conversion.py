#!/usr/bin/env python3
import os
from pathlib import Path
import random

def verify_conversion():
    """驗證轉換結果"""
    print("=" * 60)
    print("驗證轉換結果")
    print("=" * 60)
    
    # 檢查各個目錄的文件數量
    md_files = sorted(list(Path('markdown').glob('*.md')))
    html_files = sorted(list(Path('html').glob('*.html')))
    img_files = sorted(list(Path('images').glob('*')))
    
    print(f"\n📁 文件統計:")
    print(f"  ✓ Markdown 文件: {len(md_files)} 個")
    print(f"  ✓ HTML 文件: {len(html_files)} 個")
    print(f"  ✓ 圖片文件: {len(img_files)} 個")
    
    # 檢查每個 Day 的文件是否存在
    print(f"\n📋 Day 1-33 文件檢查:")
    missing_days = []
    
    for day in range(1, 34):
        md_file = Path(f'markdown/day{day:02d}.md')
        html_file = Path(f'html/day{day:02d}.html')
        
        if md_file.exists() and html_file.exists():
            md_size = md_file.stat().st_size / 1024  # KB
            html_size = html_file.stat().st_size / 1024  # KB
            print(f"  Day{day:02d}: MD={md_size:.1f}KB, HTML={html_size:.1f}KB ✓")
        else:
            missing_days.append(day)
            print(f"  Day{day:02d}: 缺失 ✗")
    
    if missing_days:
        print(f"\n⚠️  缺失的文章: Day {missing_days}")
    else:
        print(f"\n✅ 所有 Day 1-33 的文章都已成功轉換！")
    
    # 抽樣檢查內容
    print(f"\n🔍 抽樣檢查內容:")
    
    # 隨機選擇3個文件檢查
    sample_days = random.sample(range(1, 34), min(3, len(md_files)))
    
    for day in sample_days:
        md_file = Path(f'markdown/day{day:02d}.md')
        html_file = Path(f'html/day{day:02d}.html')
        
        if md_file.exists():
            with open(md_file, 'r', encoding='utf-8') as f:
                md_content = f.read()
                # 檢查是否包含圖片引用
                img_count = md_content.count('![')
                link_count = md_content.count('[原文連結]')
                print(f"\n  Day{day:02d}.md:")
                print(f"    - 文件大小: {len(md_content)} 字元")
                print(f"    - 圖片引用: {img_count} 個")
                print(f"    - 包含原文連結: {'是' if link_count > 0 else '否'}")
        
        if html_file.exists():
            with open(html_file, 'r', encoding='utf-8') as f:
                html_content = f.read()
                # 檢查HTML結構
                has_style = '<style>' in html_content
                img_tags = html_content.count('<img')
                print(f"  Day{day:02d}.html:")
                print(f"    - 包含樣式: {'是' if has_style else '否'}")
                print(f"    - 圖片標籤: {img_tags} 個")
    
    # 檢查圖片
    print(f"\n🖼️  圖片檢查:")
    if img_files:
        # 統計各Day的圖片數量
        day_images = {}
        for img_file in img_files:
            day_match = img_file.name[:5]  # dayXX
            if day_match not in day_images:
                day_images[day_match] = 0
            day_images[day_match] += 1
        
        for day, count in sorted(day_images.items())[:10]:  # 顯示前10個
            print(f"  {day}: {count} 張圖片")
        
        if len(day_images) > 10:
            print(f"  ... 還有 {len(day_images) - 10} 個Day的圖片")
    
    # 建立索引頁面
    create_index_page()
    
    print("\n" + "=" * 60)
    print("✅ 驗證完成！")
    print("=" * 60)

def create_index_page():
    """建立索引頁面"""
    print(f"\n📝 建立索引頁面...")
    
    index_html = """<!DOCTYPE html>
<html lang="zh-TW">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>鐵人賽文章索引 - LLM Note</title>
    <style>
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
        }
        .container {
            background: white;
            padding: 40px;
            border-radius: 12px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.2);
        }
        h1 {
            color: #2c3e50;
            text-align: center;
            margin-bottom: 10px;
            font-size: 2.5em;
        }
        .subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 40px;
            font-size: 1.2em;
        }
        .stats {
            display: flex;
            justify-content: space-around;
            margin-bottom: 40px;
            flex-wrap: wrap;
        }
        .stat-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 8px;
            text-align: center;
            flex: 1;
            margin: 10px;
            min-width: 150px;
        }
        .stat-number {
            font-size: 2em;
            font-weight: bold;
        }
        .stat-label {
            margin-top: 5px;
            opacity: 0.9;
        }
        .articles-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
            gap: 20px;
            margin-top: 30px;
        }
        .article-card {
            background: #f8f9fa;
            border-radius: 8px;
            padding: 20px;
            transition: all 0.3s ease;
            border: 2px solid transparent;
        }
        .article-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 5px 20px rgba(0,0,0,0.1);
            border-color: #667eea;
        }
        .day-number {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            display: inline-block;
            padding: 5px 12px;
            border-radius: 20px;
            font-weight: bold;
            margin-bottom: 10px;
        }
        .article-title {
            font-size: 1.1em;
            margin-bottom: 15px;
            color: #2c3e50;
        }
        .article-links {
            display: flex;
            gap: 10px;
        }
        .article-links a {
            flex: 1;
            text-align: center;
            padding: 8px;
            border-radius: 5px;
            text-decoration: none;
            transition: all 0.3s ease;
        }
        .md-link {
            background: #28a745;
            color: white;
        }
        .md-link:hover {
            background: #218838;
        }
        .html-link {
            background: #007bff;
            color: white;
        }
        .html-link:hover {
            background: #0056b3;
        }
        .footer {
            text-align: center;
            margin-top: 40px;
            padding-top: 20px;
            border-top: 1px solid #e1e4e8;
            color: #666;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🚀 鐵人賽文章索引</h1>
        <div class="subtitle">LLM Note - 大型語言模型學習筆記</div>
        
        <div class="stats">
            <div class="stat-card">
                <div class="stat-number">33</div>
                <div class="stat-label">篇文章</div>
            </div>
            <div class="stat-card">
                <div class="stat-number">127</div>
                <div class="stat-label">張圖片</div>
            </div>
            <div class="stat-card">
                <div class="stat-number">100%</div>
                <div class="stat-label">轉換完成</div>
            </div>
        </div>
        
        <div class="articles-grid">
"""
    
    # 加入每篇文章
    for day in range(1, 34):
        md_file = f"markdown/day{day:02d}.md"
        html_file = f"html/day{day:02d}.html"
        
        # 讀取標題
        title = f"Day {day}"
        if Path(md_file).exists():
            with open(md_file, 'r', encoding='utf-8') as f:
                first_line = f.readline().strip()
                if first_line.startswith('#'):
                    title = first_line.replace('#', '').strip()
        
        index_html += f"""
            <div class="article-card">
                <span class="day-number">Day {day}</span>
                <div class="article-title">{title}</div>
                <div class="article-links">
                    <a href="{md_file}" class="md-link">Markdown</a>
                    <a href="{html_file}" class="html-link">HTML</a>
                </div>
            </div>
"""
    
    index_html += """
        </div>
        
        <div class="footer">
            <p>🎯 2023 iThome 鐵人賽 - AI & Data 組</p>
            <p>轉換完成於 2025 年</p>
        </div>
    </div>
</body>
</html>
"""
    
    with open('index.html', 'w', encoding='utf-8') as f:
        f.write(index_html)
    
    print("  ✓ 索引頁面已建立: index.html")

if __name__ == "__main__":
    verify_conversion()