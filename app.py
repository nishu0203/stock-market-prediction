import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model
from datetime import date, timedelta
import matplotlib.dates as mdates

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(page_title="Stock Market Predictor", layout="wide")

st.title("📈 Stock Market Prediction using LSTM")

# -------------------------------
# Load Model (cached)
# -------------------------------
@st.cache_resource
def load_trained_model():
    return load_model("Stock Predictions Model.keras")

model = load_trained_model()

# -------------------------------
# Theme Selection
# -------------------------------
theme = st.selectbox("Choose Theme", ["Light", "Dark"])

def apply_theme():
    if theme == "Dark":
        plt.style.use("dark_background")
    else:
        plt.style.use("default")

# -------------------------------
# Future Prediction Function
# -------------------------------
def predict_future_prices(model, last_100_days_data, num_days, scaler):

    future_predictions_scaled = []

    if not isinstance(last_100_days_data, pd.DataFrame):
        last_100_days_data = pd.DataFrame(last_100_days_data, columns=["Close"])

    last_100_scaled = scaler.transform(last_100_days_data)

    current_input = last_100_scaled.reshape(1,100,1)

    for i in range(num_days):

        prediction_scaled = model.predict(current_input, verbose=0)[0][0]

        future_predictions_scaled.append(prediction_scaled)

        current_input = np.roll(current_input, -1, axis=1)
        current_input[0, -1, 0] = prediction_scaled

    future_predictions_scaled = np.array(future_predictions_scaled).reshape(-1,1)

    future_predictions = scaler.inverse_transform(future_predictions_scaled)

    return future_predictions


# -------------------------------
# User Input
# -------------------------------
stock = st.text_input("Enter Stock Symbol (Example: GOOG)", "GOOG")

today = date.today()

start = (today - timedelta(days=3650)).strftime("%Y-%m-%d")
end = today.strftime("%Y-%m-%d")

# -------------------------------
# Download Data
# -------------------------------
with st.spinner("Fetching stock data..."):

    data = yf.download(stock, start=start, end=end, auto_adjust=True)

if data.empty:

    st.error("Invalid stock symbol")

else:

    st.subheader(f"{stock} Stock Data (Last 10 Years)")
    st.write(data.tail())

    # -------------------------------
    # Train Test Split
    # -------------------------------
    data_train = pd.DataFrame(data.Close[0:int(len(data)*0.80)])
    data_test = pd.DataFrame(data.Close[int(len(data)*0.80):])

    scaler = MinMaxScaler(feature_range=(0,1))

    past_100_days = data_train.tail(100)

    data_test = pd.concat([past_100_days, data_test], ignore_index=True)

    scaler.fit(data_train)

    data_test_scale = scaler.transform(data_test)

    # -------------------------------
    # Moving Averages
    # -------------------------------
    ma_50 = data.Close.rolling(50).mean()
    ma_100 = data.Close.rolling(100).mean()
    ma_200 = data.Close.rolling(200).mean()

    def fix_dates():

        plt.gca().xaxis.set_major_locator(mdates.YearLocator())
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        plt.xticks(rotation=45)

    # -------------------------------
    # Chart 1
    # -------------------------------
    st.subheader("Price vs 50-Day Moving Average")

    apply_theme()

    fig1 = plt.figure(figsize=(6,3))

    plt.plot(data.Close, label="Close Price")
    plt.plot(ma_50, label="MA50")

    plt.legend()

    fix_dates()

    st.pyplot(fig1)

    # -------------------------------
    # Chart 2
    # -------------------------------
    st.subheader("Price vs 50 & 100-Day Moving Average")

    apply_theme()

    fig2 = plt.figure(figsize=(6,3))

    plt.plot(data.Close, label="Close Price")
    plt.plot(ma_50, label="MA50")
    plt.plot(ma_100, label="MA100")

    plt.legend()

    fix_dates()

    st.pyplot(fig2)

    # -------------------------------
    # Chart 3
    # -------------------------------
    st.subheader("Price vs 100 & 200-Day Moving Average")

    apply_theme()

    fig3 = plt.figure(figsize=(6,3))

    plt.plot(data.Close, label="Close Price")
    plt.plot(ma_100, label="MA100")
    plt.plot(ma_200, label="MA200")

    plt.legend()

    fix_dates()

    st.pyplot(fig3)

    # -------------------------------
    # Prepare Prediction Data
    # -------------------------------
    x = []
    y = []

    for i in range(100, data_test_scale.shape[0]):

        x.append(data_test_scale[i-100:i])
        y.append(data_test_scale[i,0])

    x, y = np.array(x), np.array(y)

    # -------------------------------
    # Model Prediction
    # -------------------------------
    predict_scaled = model.predict(x)

    predict = scaler.inverse_transform(predict_scaled)

    y_original = scaler.inverse_transform(y.reshape(-1,1))

    # -------------------------------
    # Prediction Chart
    # -------------------------------
    st.subheader("Original vs Predicted Prices")

    apply_theme()

    fig4 = plt.figure(figsize=(6,3))

    plt.plot(y_original, label="Original Price")
    plt.plot(predict, label="Predicted Price")

    plt.legend()

    st.pyplot(fig4)

    # -------------------------------
    # Future Predictions
    # -------------------------------
    st.subheader("Next Week Predicted Prices")

    last_100 = pd.DataFrame(data.Close.tail(100))

    future_predictions = predict_future_prices(model, last_100, 5, scaler)

    last_date = data.index[-1]

    future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=5, freq="B")

    future_df = pd.DataFrame(future_predictions, index=future_dates, columns=["Predicted Close"])

    st.write(future_df)

    # -------------------------------
    # Most Active Stocks
    # -------------------------------
    st.subheader("Most Active Stocks Today")

    stocks_list = ['GOOG','AAPL','MSFT','AMZN','TSLA','NVDA','META']

    active = {}

    for s in stocks_list:

        try:

            stock_data = yf.download(s, period="5d", progress=False, auto_adjust=True)

            if len(stock_data) > 1:

                last = float(stock_data['Close'].iloc[-1])
                prev = float(stock_data['Close'].iloc[-2])

                roc = ((last - prev) / prev) * 100

                active[s] = roc

        except:

            pass

    result = sorted(active.items(), key=lambda item: abs(item[1]), reverse=True)

    for sym, change in result:

        st.write(f"**{sym}** : {change:.2f}%")