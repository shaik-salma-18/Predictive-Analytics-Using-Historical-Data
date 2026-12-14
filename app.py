import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Predictive Analytics Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Predictive Analytics Using Historical Data")
st.write("Analyze historical sales data and forecast future trends.")

# Load dataset
uploaded_file = st.file_uploader("Upload your CSV dataset", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    df = pd.read_csv("historical_data.csv")

# Data cleaning
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")
df = df.dropna(subset=["Date", "Sales"])
df = df.sort_values("Date").reset_index(drop=True)

if len(df) < 4:
    st.error("Please upload at least 4 valid records.")
    st.stop()

st.subheader("1. Historical Data")
st.dataframe(df, use_container_width=True)

# Key metrics
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Sales", f"₹{df['Sales'].sum():,.0f}")

with col2:
    st.metric("Average Sales", f"₹{df['Sales'].mean():,.0f}")

with col3:
    st.metric("Total Records", len(df))

# Historical trend
st.subheader("2. Historical Sales Trend")

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(df["Date"], df["Sales"], marker="o")
ax.set_xlabel("Date")
ax.set_ylabel("Sales")
ax.set_title("Historical Sales Trend")
ax.grid(True)

st.pyplot(fig)
plt.close(fig)

# Prepare data
df["Time"] = np.arange(len(df))

X = df["Time"].values
y = df["Sales"].values

# Train-test split
split = int(len(df) * 0.8)

X_train = X[:split]
X_test = X[split:]
y_train = y[:split]
y_test = y[split:]

# Linear Regression using NumPy
slope, intercept = np.polyfit(X_train, y_train, 1)

y_pred = slope * X_test + intercept
# Model Evaluation

mae = np.mean(np.abs(y_test - y_pred))

rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))

ss_total = np.sum((y_test - np.mean(y_test)) ** 2)
ss_residual = np.sum((y_test - y_pred) ** 2)

r2 = 1 - (ss_residual / ss_total) if ss_total != 0 else 0

st.subheader("3. Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric("MAE", f"{mae:,.2f}")
col2.metric("RMSE", f"{rmse:,.2f}")
col3.metric("R² Score", f"{r2:.3f}")

# Actual vs Predicted Graph

st.subheader("4. Actual vs Predicted Sales")

fig, ax = plt.subplots(figsize=(10, 4))

ax.plot(
    df["Date"].iloc[split:],
    y_test,
    marker="o",
    label="Actual Sales"
)

ax.plot(
    df["Date"].iloc[split:],
    y_pred,
    marker="s",
    label="Predicted Sales"
)

ax.set_xlabel("Date")
ax.set_ylabel("Sales")
ax.set_title("Actual vs Predicted Sales")
ax.legend()
ax.grid(True)

st.pyplot(fig)
plt.close(fig)

# Future Sales Forecast

st.subheader("5. Future Sales Forecast")

months = st.slider(
    "Select Future Months",
    min_value=1,
    max_value=12,
    value=6
)

future_X = np.arange(len(df), len(df) + months)

future_sales = slope * future_X + intercept

future_dates = pd.date_range(
    start=df["Date"].iloc[-1] + pd.DateOffset(months=1),
    periods=months,
    freq="MS"
)

forecast_df = pd.DataFrame({
    "Date": future_dates,
    "Predicted Sales": np.maximum(future_sales, 0)
})

st.dataframe(forecast_df, use_container_width=True)

# Forecast Visualization

fig, ax = plt.subplots(figsize=(10, 4))

ax.plot(
    df["Date"],
    df["Sales"],
    marker="o",
    label="Historical Sales"
)

ax.plot(
    future_dates,
    forecast_df["Predicted Sales"],
    marker="s",
    linestyle="--",
    label="Future Forecast"
)

ax.set_xlabel("Date")
ax.set_ylabel("Sales")
ax.set_title("Future Sales Forecast")
ax.legend()
ax.grid(True)

st.pyplot(fig)
plt.close(fig)

# Download Forecast

csv = forecast_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Forecast CSV",
    data=csv,
    file_name="sales_forecast.csv",
    mime="text/csv"
)

st.success("Predictive Analytics Dashboard Completed Successfully!")