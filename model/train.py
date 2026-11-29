
import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

# 1. 读取每日销售额数据
df = pd.read_csv("data/daily_sales.csv")

# 2. 整理日期
df["transaction_date"] = pd.to_datetime(df["transaction_date"])

df["year"] = df["transaction_date"].dt.year
df["month"] = df["transaction_date"].dt.month
df["day"] = df["transaction_date"].dt.day
df["weekday"] = df["transaction_date"].dt.dayofweek
df["is_weekend"] = (df["weekday"] >= 5).astype(int)

# 3. 设置预测特征和目标
X = df[["year", "month", "day", "weekday", "is_weekend"]]
y = df["sales"]

# 4. 划分训练数据和测试数据
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. 训练两个模型
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
}

best_model = None
best_score = float("-inf")

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    score = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5

    print("\n模型：", name)
    print("R²：", round(score, 3))
    print("平均绝对误差：", round(mae, 2))
    print("RMSE：", round(rmse, 2))

    if score > best_score:
        best_score = score
        best_model = model

# 6. 保存表现较好的模型
joblib.dump(best_model, "model/model.joblib")

print("\n训练完成！")
print("最佳 R²：", round(best_score, 3))
print("模型已保存到 model/model.joblib")
