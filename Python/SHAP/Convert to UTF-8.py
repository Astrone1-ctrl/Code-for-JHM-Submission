import pandas as pd

# 读取Excel文件
df = pd.read_excel('XXX.xlsx')

# 保存为UTF-8编码的CSV
df.to_csv('XXX.xlsx', encoding='utf-8', index=False)
print("文件已保存为UTF-8编码的CSV格式")