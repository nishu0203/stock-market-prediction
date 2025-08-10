import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import Dense, Dropout, LSTM
from datetime import date, timedelta

# --- 1. Data Acquisition ---
# Define the date range and stock symbol
today = date.today()
end = today.strftime('%Y-%m-%d')
start = (today - timedelta(days=365 * 10)).strftime('%Y-%m-%d')
stock = 'GOOG'

# Download the data from Yahoo Finance
print(f"Downloading data for {stock} from {start} to {end}...")
data = yf.download(stock, start, end)

# Reset the index to make 'Date' a regular column and drop any rows with missing values
data.reset_index(inplace=True)
data.dropna(inplace=True)
print("\nFirst 5 rows of the downloaded data:")
print(data.head())

# --- 2. Data Visualization (Moving Averages) ---
# Calculate the 100-day moving average
ma_100_days = data.Close.rolling(100).mean()
plt.figure(figsize=(10, 6))
plt.plot(ma_100_days, 'r', label='100-Day MA')
plt.plot(data.Close, 'g', label='Close Price')
plt.title(f"{stock} Stock Price with 100-Day Moving Average")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.show()

# Calculate the 200-day moving average
ma_200_days = data.Close.rolling(200).mean()
plt.figure(figsize=(10, 6))
plt.plot(ma_100_days, 'r', label='100-Day MA')
plt.plot(ma_200_days, 'b', label='200-Day MA')
plt.plot(data.Close, 'g', label='Close Price')
plt.title(f"{stock} Stock Price with Moving Averages")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.show()

# --- 3. Data Preparation for Model ---
# Split data into training and testing sets (80% train, 20% test)
data_train = pd.DataFrame(data.Close[0: int(len(data) * 0.80)])
data_test = pd.DataFrame(data.Close[int(len(data) * 0.80): len(data)])

print(f"\nTraining data size: {data_train.shape[0]} rows")
print(f"Testing data size: {data_test.shape[0]} rows")

# Scale the training data to a range of [0, 1]
scaler = MinMaxScaler(feature_range=(0, 1))
data_train_scale = scaler.fit_transform(data_train)

# Create the training sequences (X) and labels (Y) for the LSTM model
# Each sequence is a 100-day window, with the 101st day as the label
x = []
y = []
for i in range(100, data_train_scale.shape[0]):
    x.append(data_train_scale[i-100:i])
    y.append(data_train_scale[i, 0])

x, y = np.array(x), np.array(y)

# --- 4. Building and Training the LSTM Model ---
print("\nBuilding and compiling the LSTM model...")
model = Sequential()

# Add LSTM layers with Dropout for regularization
model.add(LSTM(units=50, activation='relu', return_sequences=True, input_shape=((x.shape[1], 1))))
model.add(Dropout(0.2))

model.add(LSTM(units=60, activation='relu', return_sequences=True))
model.add(Dropout(0.3))

model.add(LSTM(units=80, activation='relu', return_sequences=True))
model.add(Dropout(0.4))

model.add(LSTM(units=120, activation='relu'))
model.add(Dropout(0.5))

# Add the output layer
model.add(Dense(units=1))

model.compile(optimizer='adam', loss='mean_squared_error')
print("Model compiled.")

# Train the model
print("Training the model...")
model.fit(x, y, epochs=50, batch_size=32, verbose=1)

# Display a summary of the model's architecture
print("\nModel Summary:")
model.summary()

# --- 5. Predicting on Test Data ---
# To predict on the test set, we need the last 100 days of the training set
pas_100_days = data_train.tail(100)
data_test_for_prediction = pd.concat([pas_100_days, data_test], ignore_index=True)

# Scale the test data using the *same scaler* fitted on the training data
data_test_scale = scaler.transform(data_test_for_prediction)

# Create sequences for the test set
x_test = []
y_test = []
for i in range(100, data_test_scale.shape[0]):
    x_test.append(data_test_scale[i-100:i])
    y_test.append(data_test_scale[i, 0])

x_test, y_test = np.array(x_test), np.array(y_test)

# Make predictions
print("\nMaking predictions on the test data...")
y_predict_scaled = model.predict(x_test)

# Inverse transform the scaled predictions and actual values to their original scale
y_predict = scaler.inverse_transform(y_predict_scaled)
y_actual = scaler.inverse_transform(y_test.reshape(-1, 1))

# --- 6. Visualization of Results ---
plt.figure(figsize=(12, 8))
plt.plot(y_predict, 'r', label='Predicted Price')
plt.plot(y_actual, 'g', label='Original Price')
plt.title(f"{stock} Original Price vs Predicted Price")
plt.xlabel('Time')
plt.ylabel('Price')
plt.legend()
plt.show()

# --- 7. Save the Model ---
print("\nSaving the trained model...")
model.save('Stock Predictions Model.keras')
print("Model saved successfully as 'Stock Predictions Model.keras'.")