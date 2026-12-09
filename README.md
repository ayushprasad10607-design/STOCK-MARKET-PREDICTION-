# STOCK-MARKET-PREDICTION-
```python
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="HDFC Stock Market Analyzer",
    page_icon="📈",
    layout="wide"
)

st.title("📈 HDFC Bank Stock Market Analysis")
st.subheader("Stock Price Analysis and Machine Learning Prediction")

# --------------------------------
# LOAD DATASET
# --------------------------------

@st.cache_data
def load_data():

    df = pd.read_csv("data/hdfc_stock_data.csv")

    df.columns = df.columns.str.strip()

    numeric_columns = [
        "OPEN", "HIGH", "LOW", "PREV. CLOSE",
        "ltp", "close", "vwap", "VOLUME"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace(",", ""),
            errors="coerce"
        )

    df["Date"] = pd.to_datetime(
        df["Date"],
        dayfirst=True,
        errors="coerce"
    )

    df.dropna(subset=["Date", "close"], inplace=True)

    df.sort_values("Date", inplace=True)

    return df


df = load_data()

# --------------------------------
# DATA OVERVIEW
# --------------------------------

st.header("1. Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", len(df))
col2.metric("Total Columns", len(df.columns))
col3.metric("Missing Values", int(df.isnull().sum().sum()))

st.dataframe(df.head(10), use_container_width=True)

# --------------------------------
# DESCRIPTIVE STATISTICS
# --------------------------------

st.header("2. Statistical Analysis")

st.dataframe(df.describe(), use_container_width=True)

# --------------------------------
# STOCK PRICE VISUALIZATION
# --------------------------------

st.header("3. Stock Price Trend")

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(df["Date"], df["close"])

ax.set_title("HDFC Bank Closing Price")
ax.set_xlabel("Date")
ax.set_ylabel("Closing Price")

ax.grid(True)

st.pyplot(fig)

# --------------------------------
# VOLUME ANALYSIS
# --------------------------------

st.header("4. Trading Volume Analysis")

fig, ax = plt.subplots(figsize=(12, 5))

ax.bar(df["Date"], df["VOLUME"])

ax.set_title("Daily Trading Volume")
ax.set_xlabel("Date")
ax.set_ylabel("Volume")

st.pyplot(fig)

# --------------------------------
# CORRELATION ANALYSIS
# --------------------------------

st.header("5. Correlation Analysis")

numeric_df = df.select_dtypes(include=np.number)

fig, ax = plt.subplots(figsize=(10, 6))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    ax=ax
)

st.pyplot(fig)

# --------------------------------
# FEATURE ENGINEERING
# --------------------------------

st.header("6. Machine Learning Model")

data = df.copy()

data["Previous_Close"] = data["close"].shift(1)
data["Previous_2_Close"] = data["close"].shift(2)
data["Previous_3_Close"] = data["close"].shift(3)

data["Moving_Average_5"] = data["close"].rolling(5).mean()

data["Moving_Average_10"] = data["close"].rolling(10).mean()

data["Daily_Return"] = data["close"].pct_change()

data["Target"] = data["close"].shift(-1)

data.dropna(inplace=True)

# --------------------------------
# TRAIN TEST SPLIT
# --------------------------------

features = [
    "Previous_Close",
    "Previous_2_Close",
    "Previous_3_Close",
    "Moving_Average_5",
    "Moving_Average_10",
    "Daily_Return"
]

X = data[features]
y = data["Target"]

split = int(len(data) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

# --------------------------------
# RANDOM FOREST MODEL
# --------------------------------

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    max_depth=8
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

# --------------------------------
# MODEL EVALUATION
# --------------------------------

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

col1, col2, col3 = st.columns(3)

col1.metric("MAE", round(mae, 2))
col2.metric("RMSE", round(rmse, 2))
col3.metric("R2 Score", round(r2, 3))

# --------------------------------
# ACTUAL VS PREDICTED
# --------------------------------

st.header("7. Actual vs Predicted Stock Prices")

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    y_test.values,
    label="Actual Price"
)

ax.plot(
    predictions,
    label="Predicted Price"
)

ax.set_title("Actual vs Predicted HDFC Stock Price")

ax.set_xlabel("Test Observations")
ax.set_ylabel("Stock Price")

ax.legend()

ax.grid(True)

st.pyplot(fig)

# --------------------------------
# NEXT SESSION EXPERIMENTAL ESTIMATE
# --------------------------------

st.header("8. Next Trading Session Estimate")

latest_data = data.iloc[[-1]][features]

next_price = model.predict(latest_data)[0]

st.success(
    f"Experimental estimated next closing price: ₹{next_price:.2f}"
)

st.warning(
    "Educational project only. This is not a live stock forecast "
    "or investment recommendation."
)

# --------------------------------
# DOWNLOAD DATA
# --------------------------------

st.header("9. Download Dataset")

csv = df.to_csv(index=False)

st.download_button(
    label="Download Cleaned Dataset",
    data=csv,
    file_name="HDFC_Cleaned_Data.csv",
    mime="text/csv"
)

st.success("HDFC Stock Analysis Completed Successfully!")
```
