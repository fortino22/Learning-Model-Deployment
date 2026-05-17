import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

st.set_page_config(page_title="Advertising · Linear Regression", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("/data/Advertising.csv", index_col=0)

df = load_data()

st.sidebar.title("Controls")

features = st.sidebar.multiselect(
    "Feature columns (X)",
    options=["TV", "Radio", "Newspaper"],
    default=["TV", "Radio", "Newspaper"]
)

test_size = st.sidebar.slider("Test split %", 10, 40, 20, step=5)
random_state = st.sidebar.slider("Random seed", 0, 99, 42)

st.sidebar.markdown("---")
st.sidebar.subheader("Live Prediction")
pred_inputs = {}
for feat in ["TV", "Radio", "Newspaper"]:
    pred_inputs[feat] = st.sidebar.number_input(
        f"{feat} budget ($k)",
        min_value=0.0,
        max_value=500.0,
        value=float(df[feat].mean()),
        step=1.0,
        disabled=(feat not in features)
    )

st.title("Advertising — Linear Regression")
st.caption("Predict Sales from TV, Radio, and Newspaper ad spend.")

if not features:
    st.warning("Select at least one feature in the sidebar.")
    st.stop()

X = df[features]
y = df["Sales"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size / 100, random_state=random_state
)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

r2   = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

c1, c2, c3, c4 = st.columns(4)
c1.metric("R² Score",   f"{r2:.4f}")
c2.metric("RMSE",       f"{rmse:.4f}")
c3.metric("Train rows", len(X_train))
c4.metric("Test rows",  len(X_test))

st.divider()

left, right = st.columns(2)

with left:
    st.subheader("Actual vs Predicted")
    fig, ax = plt.subplots()
    ax.scatter(y_test, y_pred, alpha=0.7)
    lim = [min(y_test.min(), y_pred.min()) - 1, max(y_test.max(), y_pred.max()) + 1]
    ax.plot(lim, lim, "r--", linewidth=1, label="Perfect fit")
    ax.set_xlabel("Actual Sales")
    ax.set_ylabel("Predicted Sales")
    ax.legend()
    st.pyplot(fig, use_container_width=True)
    plt.close()

with right:
    st.subheader("Residuals")
    residuals = y_test - y_pred
    fig, ax = plt.subplots()
    ax.scatter(y_pred, residuals, alpha=0.7)
    ax.axhline(0, color="red", linewidth=1, linestyle="--")
    ax.set_xlabel("Predicted Sales")
    ax.set_ylabel("Residuals")
    st.pyplot(fig, use_container_width=True)
    plt.close()

# ── Coefficients ───────────────────────────────────────────────────────────────
st.subheader("Model Coefficients")
coef_df = pd.DataFrame({
    "Feature":     features,
    "Coefficient": model.coef_
}).set_index("Feature")
st.bar_chart(coef_df)
st.caption(f"Intercept: {model.intercept_:.4f}")

st.divider()

st.subheader("Live Prediction")
input_row = pd.DataFrame([[pred_inputs[f] for f in features]], columns=features)
prediction = model.predict(input_row)[0]
st.metric("Predicted Sales", f"${prediction:.2f}k")

with st.expander("Raw dataset"):
    st.dataframe(df, use_container_width=True)