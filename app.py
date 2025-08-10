import numpy as np
import pandas as pd
import yfinance as yf
from keras.models import load_model
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from datetime import date, timedelta

# --- Model Loading ---
# IMPORTANT: Update this path to where your 'Stock Predictions Model.keras' file is located
# For example: model = load_model('C:/Users/YourUser/Documents/Stock_price_prediction/Stock Predictions Model.keras')
# If the model file is in the same directory as app.py, you can use:
# model = load_model('Stock Predictions Model.keras')
model = load_model('D:\\P NISHANT\\OneDrive\\文件\\Stock_price_prediction\\Stock Predictions Model.keras')

# --- Helper Function for Future Predictions ---
def predict_future_prices(model, last_100_days_data, num_days, scaler):
    """
    Predicts future stock prices based on the last 100 days of data.

    Args:
        model: The trained Keras LSTM model.
        last_100_days_data (pd.DataFrame): DataFrame containing the last 100 closing prices.
        num_days (int): The number of future days to predict.
        scaler: The MinMaxScaler object used for scaling.

    Returns:
        np.array: Predicted future prices in their original scale.
    """
    future_predictions_scaled = []
    
    # Ensure the input data is a DataFrame with a 'Close' column for scaling
    if not isinstance(last_100_days_data, pd.DataFrame):
        last_100_days_data = pd.DataFrame(last_100_days_data, columns=['Close'])

    # Fit and transform the last 100 days data using the scaler
    # We fit_transform here to ensure the scaler is correctly set up for the current data range
    # for the rolling prediction.
    last_100_days_scaled = scaler.fit_transform(last_100_days_data)
    
    # Initialize the current input sequence for the model
    # It needs to be 3D: (1, 100, 1)
    current_input = last_100_days_scaled.reshape(1, 100, 1)
    
    for _ in range(num_days):
        # Predict the next day's price
        prediction_scaled = model.predict(current_input, verbose=0)[0, 0]
        
        # Add the prediction to our list
        future_predictions_scaled.append(prediction_scaled)
        
        # Update the input sequence for the next prediction
        # Shift all elements one position to the left and add the new prediction at the end
        current_input = np.roll(current_input, -1, axis=1)
        current_input[0, -1, 0] = prediction_scaled
        
    # Inverse transform the predictions to original prices
    future_predictions_scaled = np.array(future_predictions_scaled).reshape(-1, 1)
    future_predictions = scaler.inverse_transform(future_predictions_scaled)
    
    return future_predictions

# --- Streamlit App Layout ---
st.header('Stock Market Predictor')

stock = st.text_input('Enter Stock Symbol (e.g., GOOG)', 'GOOG')

# --- Dynamic Date Range Calculation ---
today = date.today()
end = today.strftime('%Y-%m-%d')
start = (today - timedelta(days=365 * 10)).strftime('%Y-%m-%d')

# --- Fetch Stock Data ---
data = yf.download(stock, start, end)

if data.empty:
    st.error(f"Could not download data for {stock}. Please check the symbol.")
else:
    st.subheader(f'Stock Data for {stock} (Last 10 Years)')
    st.write(data)

    # --- Data Preparation for Model ---
    # Ensure data.Close is a DataFrame for MinMaxScaler
    data_train = pd.DataFrame(data.Close[0: int(len(data) * 0.80)])
    data_test = pd.DataFrame(data.Close[int(len(data) * 0.80): len(data)])

    # Initialize scaler
    scaler = MinMaxScaler(feature_range=(0, 1)) 

    # Prepare test data for prediction
    pas_100_days = data_train.tail(100)
    data_test_for_prediction = pd.concat([pas_100_days, data_test], ignore_index=True)
    
    # Scale data for model prediction
    # Fit the scaler on the training data for consistent scaling
    scaler.fit(data_train)
    data_test_scale = scaler.transform(data_test_for_prediction)

    # --- Plotting Moving Averages ---
    st.subheader('Price vs MA50')
    ma_50_days = data.Close.rolling(50).mean()
    fig1 = plt.figure(figsize=(8, 6))
    plt.plot(ma_50_days, 'r', label='MA50')
    plt.plot(data.Close, 'g', label='Close Price')
    plt.legend()
    plt.title(f'{stock} Price vs 50-Day Moving Average')
    plt.xlabel('Date')
    plt.ylabel('Price')
    st.pyplot(fig1)

    st.subheader('Price vs MA50 vs MA100')
    ma_100_days = data.Close.rolling(100).mean()
    fig2 = plt.figure(figsize=(8, 6))
    plt.plot(ma_50_days, 'r', label='MA50')
    plt.plot(ma_100_days, 'b', label='MA100')
    plt.plot(data.Close, 'g', label='Close Price')
    plt.legend()
    plt.title(f'{stock} Price vs 50-Day & 100-Day Moving Averages')
    plt.xlabel('Date')
    plt.ylabel('Price')
    st.pyplot(fig2)

    st.subheader('Price vs MA100 vs MA200')
    ma_200_days = data.Close.rolling(200).mean()
    fig3 = plt.figure(figsize=(8, 6))
    plt.plot(ma_100_days, 'r', label='MA100')
    plt.plot(ma_200_days, 'b', label='MA200')
    plt.plot(data.Close, 'g', label='Close Price')
    plt.legend()
    plt.title(f'{stock} Price vs 100-Day & 200-Day Moving Averages')
    plt.xlabel('Date')
    plt.ylabel('Price')
    st.pyplot(fig3)

    # --- Prepare X and Y for Model Prediction (Historical Test Data) ---
    x = []
    y = []

    for i in range(100, data_test_scale.shape[0]):
        x.append(data_test_scale[i - 100:i])
        y.append(data_test_scale[i, 0])

    x, y = np.array(x), np.array(y)

    # --- Make Historical Predictions ---
    predict_scaled = model.predict(x)

    # Inverse transform predictions and actual values
    # Use the scaler that was fitted on the training data
    predict = scaler.inverse_transform(predict_scaled)
    y_original = scaler.inverse_transform(y.reshape(-1, 1)) # Reshape y for inverse_transform

    st.subheader('Original Price vs Predicted Price (Historical Test Data)')
    fig4 = plt.figure(figsize=(8, 6))
    plt.plot(y_original, 'g', label='Original Price')
    plt.plot(predict, 'r', label='Predicted Price')
    plt.xlabel('Time')
    plt.ylabel('Price')
    plt.legend()
    plt.title(f'{stock} Original vs Predicted Prices')
    st.pyplot(fig4)

    # --- Next Week Predicted Stock Price ---
    st.subheader('Next Week Predicted Stock Prices')
    
    # Get the last 100 days of the stock data for future prediction
    # Ensure it's a DataFrame with 'Close' column
    last_100_days_for_future_prediction = pd.DataFrame(data.Close.tail(100))
    
    # Predict the prices for the next 5 trading days
    next_week_predictions = predict_future_prices(model, last_100_days_for_future_prediction, 5, scaler)
    
    # Create a DataFrame for better display with dates
    last_date = data.index[-1]
    future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=5, freq='B') # 'B' for business day
    next_week_df = pd.DataFrame(next_week_predictions, index=future_dates, columns=['Predicted Close'])
    
    st.write(next_week_df)

    # --- Stocks with High Rate of Change ---
    st.subheader('Stocks with High Rate of Change')
    
    # Example list of stocks to analyze
    # You can expand this list with more stocks
    stocks_to_analyze = ['GOOG', 'AAPL', 'MSFT', 'AMZN', 'TSLA', 'NVDA', 'FB']
    
    active_stocks = {}
    
    for s_symbol in stocks_to_analyze:
        try:
            # Download recent data for the stock (e.g., last 5 days)
            stock_data = yf.download(s_symbol, period='5d', progress=False) # progress=False to suppress download messages
            
            # Extract single values using .item() to ensure they are not Series objects
            if len(stock_data) > 1:
                last_price = stock_data['Close'].iloc[-1].item()
                previous_price = stock_data['Close'].iloc[-2].item()
                rate_of_change = ((last_price - previous_price) / previous_price) * 100
                active_stocks[s_symbol] = rate_of_change
        except Exception as e:
            # st.warning(f"Could not retrieve data for {s_symbol}: {e}") # Commented out to avoid clutter
            pass # Silently skip stocks that fail to download data
            
    # Sort stocks by their absolute rate of change (highest change, positive or negative)
    sorted_active_stocks = sorted(active_stocks.items(), key=lambda item: abs(item[1]), reverse=True)
    
    if sorted_active_stocks:
        st.write("Based on the daily percentage change, here are some active stocks:")
        for stock_symbol, change_rate in sorted_active_stocks:
            st.write(f"- **{stock_symbol}**: {change_rate:.2f}% change in the last trading day")
    else:
        st.write("No active stocks found or data could not be retrieved for the selected symbols.")

   