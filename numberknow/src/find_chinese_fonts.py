# 文件名: find_chinese_fonts.py
import matplotlib.font_manager as fm
from pathlib import Path

# 获取所有系统字体文件路径
# 'fallback_to_default=False' 确保我们只找系统里实际存在的字体
font_files = fm.findSystemFonts(fontpaths=None, fontext='ttf')

print("--- 在你的macOS上找到的可能的中文字体 ---")
print("请从下面的列表中选择一个字体名，然后复制到你的 train.py 文件中。\n")

found_fonts = set() # 用集合来避免重复打印

# 遍历所有字体文件
for font_file in font_files:
    # 我们只关心常见的几种中文字体关键字
    font_filename = Path(font_file).name
    if any(keyword.lower() in font_filename.lower() for keyword in ['PingFang', 'Heiti', 'Songti', 'Kaiti', 'STHeiti', 'SimHei']):
        try:
            # 从字体文件路径获取字体的属性
            font_prop = fm.FontProperties(fname=font_file)
            # 获取Matplotlib内部识别的字体名
            font_name = font_prop.get_name()
            
            if font_name not in found_fonts:
                # 打印字体名和它的文件路径，方便排查
                print(f"字体名: {font_name}  <---- 文件路径: {font_file}")
                found_fonts.add(font_name)
        except Exception as e:
            # 某些字体文件可能已损坏或无法读取，跳过它们
            # print(f"无法读取字体 {font_file}: {e}")
            pass

if not found_fonts:
    print("没有找到常见的中文字体。你的系统可能需要安装中文字体包。")

print("\n--- 查找结束 ---")