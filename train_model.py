import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# Dữ liệu mẫu (bạn có thể thay bằng dữ liệu thực tế đo được)
data = pd.DataFrame({
    'G': [600, 700, 800],
    'T': [30, 32, 35],
    'P': [85, 95, 100]
})

# Chia biến độc lập và phụ thuộc
X = data[['G', 'T']]
y = data['P']

# Huấn luyện mô hình
model = LinearRegression()
model.fit(X, y)

# Lưu mô hình ra file
joblib.dump(model, 'model.pkl')

print("✅ Mô hình đã được lưu vào model.pkl")
