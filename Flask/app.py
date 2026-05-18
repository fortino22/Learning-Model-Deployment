from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

app = Flask(__name__)

df = pd.read_csv("/data/Advertising.csv", index_col=0)

MODEL_PATH = "/data/model.pkl"


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    body = request.get_json()

    print("Incoming Request Body:", body)

    missing = [f for f in ["TV", "Radio", "Newspaper"] if f not in body]

    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    test_size    = body.get("test_size", 20) / 100
    random_state = body.get("random_state", 42)

    X = df[["TV", "Radio", "Newspaper"]]
    y = df["Sales"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    y_pred = model.predict(X_test)
    r2   = r2_score(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    row = pd.DataFrame([[body["TV"], body["Radio"], body["Newspaper"]]],
                       columns=["TV", "Radio", "Newspaper"])
    prediction = model.predict(row)[0]

    return jsonify({
        "predicted_sales": round(float(prediction), 4),
        "r2":              round(r2, 4),
        "rmse":            round(rmse, 4),
        "train_rows":      len(X_train),
        "test_rows":       len(X_test),
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
