import pandas as pd

# 读取 Excel 数据
df = pd.read_excel("data/Coffee Shop Sales.xlsx")

# 计算每笔交易的销售额
df["sales"] = df["transaction_qty"] * df["unit_price"]

# 按日期统计每日销售额
daily_sales = df.groupby("transaction_date")["sales"].sum().reset_index()

# 保存整理后的数据
daily_sales.to_csv("data/daily_sales.csv", index=False)

# 显示结果
print(daily_sales.head())
print("每日数据总数：", len(daily_sales))