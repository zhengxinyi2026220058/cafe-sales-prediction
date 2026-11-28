
import pandas as pd
import joblib
import calendar

# 加载训练好的模型
model = joblib.load("model/model.joblib")


# 预测某一天的销售额
def predict_sales(date):
    date = pd.to_datetime(date)

    data = pd.DataFrame([{
        "year": date.year,
        "month": date.month,
        "day": date.day,
        "weekday": date.dayofweek,
        "is_weekend": 1 if date.dayofweek >= 5 else 0
    }])

    prediction = model.predict(data)

    return prediction[0]


# 预测一周的销售额
def predict_week(start_date):
    dates = pd.date_range(start=start_date, periods=7)

    total = 0

    for date in dates:
        total += predict_sales(date)

    return total


# 预测一个月的销售额
def predict_month(year, month):
    days = calendar.monthrange(year, month)[1]

    total = 0

    for day in range(1, days + 1):
        date = f"{year}-{month:02d}-{day:02d}"
        total += predict_sales(date)

    return total


# 主程序
print("==============================")
print("      咖啡店销售额预测系统")
print("==============================")

while True:
    print("\n请选择功能")
    print("1. 每日销售额预测")
    print("2. 每周销售额预测")
    print("3. 每月销售额预测")
    print("q. 退出程序")

    choice = input("请输入选项：")

    try:
        if choice == "1":
            date = input("请输入日期（例如 2023-07-01）：")
            result = predict_sales(date)
            print("预测每日销售额：", round(result, 2))

        elif choice == "2":
            date = input("请输入一周的开始日期：")
            result = predict_week(date)
            print("预测每周销售额：", round(result, 2))

        elif choice == "3":
            year = int(input("请输入年份："))
            month = int(input("请输入月份："))
            result = predict_month(year, month)
            print("预测每月销售额：", round(result, 2))

        elif choice.lower() == "q":
            print("程序已退出")
            break

        else:
            print("选项错误，请重新输入！")

    except (ValueError, TypeError):
        print("输入格式错误，请重新输入！")
