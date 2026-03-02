import os
import pandas as pd
import joblib
from datetime import datetime
from flask import Flask, render_template, jsonify, request
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

CSV_FILE = "data.csv"

# ================== Huấn luyện mô hình ==================
def train_model():
    data = pd.DataFrame({
        'G': [600, 700, 800],
        'T': [30, 32, 35],
        'P': [85, 95, 100]
    })

    X, y = data[['G', 'T']], data['P']
    model = LinearRegression()
    model.fit(X, y)
    joblib.dump(model, "model.pkl")
    return model

if os.path.exists("model.pkl"):
    model = joblib.load("model.pkl")
else:
    model = train_model()

# ================== Lưu dữ liệu ==================
def save_data(G, T, P_thuc, U, I):

    if G <= 0 or T <= 0 or P_thuc < 0 or U < 0 or I < 0:
        return {"error": "Dữ liệu không hợp lệ"}

    P_du = model.predict([[G, T]])[0]
    P_du = max(0, P_du)

    status = "Bình thường" if P_thuc >= P_du * 0.9 else "⚠️ Hiệu suất thấp"

    new_row = {
        "timestamp": datetime.now(),
        "G": G,
        "T": T,
        "P_thuc": P_thuc,
        "P_du": round(P_du, 2),
        "U": U,
        "I": I,
        "status": status
    }

    df = pd.DataFrame([new_row])

    # Tạo file nếu chưa tồn tại
    if not os.path.exists(CSV_FILE):
        df.to_csv(CSV_FILE, index=False)
    else:
        df.to_csv(CSV_FILE, mode="a", index=False, header=False)

    return new_row

# ================== API nhận dữ liệu từ STM32 ==================
@app.route("/api/data", methods=["POST"])
def receive_data():
    try:
        data = request.json

        G = float(data["G"])
        T = float(data["T"])
        P_thuc = float(data["P_thuc"])
        U = float(data["U"])
        I = float(data["I"])

        result = save_data(G, T, P_thuc, U, I)

        if "error" in result:
            return jsonify(result), 400

        return jsonify({"message": "Data saved", "status": "success"})

    except Exception as e:
        return jsonify({"error": str(e)}), 400

# ================== Trang chủ ==================
@app.route("/")
def index():
    data = []

    if os.path.exists(CSV_FILE):
        df = pd.read_csv(CSV_FILE)
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df = df.tail(50)
            data = df.to_dict(orient="records")

    return render_template("index.html", data=data)

# ================== API lấy dữ liệu biểu đồ ==================
@app.route("/data")
def get_data():

    if not os.path.exists(CSV_FILE):
        return jsonify({"labels": [], "P_thuc": [], "P_du": []})

    df = pd.read_csv(CSV_FILE)
    if df.empty:
        return jsonify({"labels": [], "P_thuc": [], "P_du": []})

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    grouped = df.groupby(df["timestamp"].dt.date)[["P_thuc", "P_du"]].sum()

    return jsonify({
        "labels": [str(x) for x in grouped.index],
        "P_thuc": [round(v, 2) for v in grouped["P_thuc"]],
        "P_du": [round(v, 2) for v in grouped["P_du"]]
    })

# ================== Chạy server ==================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)