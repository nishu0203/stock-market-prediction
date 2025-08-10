# Stock Market Predictor

A predictive analytics platform that forecasts future stock prices using a deep learning model and visualizes historical data trends.

## Features

-   **Stock Data Analysis:** Fetches and displays historical stock data for any given stock symbol.
-   **Moving Averages:** Visualizes the 50, 100, and 200-day moving averages to help identify trends.
-   **LSTM Price Prediction:** Uses a trained Long Short-Term Memory (LSTM) neural network to predict future stock prices.
-   **Model Validation:** Compares the model's historical predictions against actual prices to demonstrate its performance.
-   **Interactive Dashboard:** A user-friendly web interface built with Streamlit for easy interaction.

## Technologies Used

-   **Python:** The core programming language for the project.
-   **Streamlit:** For creating the interactive web application.
-   **Keras/TensorFlow:** For building and training the deep learning LSTM model.
-   **yfinance:** To fetch real-time and historical stock market data from Yahoo Finance.
-   **Pandas & NumPy:** For data manipulation and numerical operations.
-   **Matplotlib:** For creating the data visualizations and plots.
-   **Scikit-learn:** For data scaling and preprocessing.

## Getting Started

Follow these instructions to set up and run the project on your local machine.

### Prerequisites

-   Python 3.7 or higher installed.

### Installation

1.  Clone this repository to your local machine:
    ```bash
    git clone [your_repository_url]
    cd stock-market-predictor
    ```

2.  Install the required Python libraries using the `requirements.txt` file:
    ```bash
    pip install -r requirements.txt
    ```

### Running the Application

1.  Make sure you have your trained `Stock Predictions Model.keras` file in the same directory as your `app.py` script.
2.  Run the Streamlit application from your terminal:
    ```bash
    streamlit run app.py
    ```
3.  Your app will automatically open in your web browser. If it doesn't, navigate to `http://localhost:8501`.

## Deployment

To deploy your application and share it with others, you can use one of the following methods:

### Streamlit Community Cloud

This is the recommended free and official way to deploy.

1.  Push all your project files (including `requirements.txt` and `app.py`) to a public GitHub repository.
2.  Go to the [Streamlit Community Cloud](https://streamlit.io/cloud) and sign in with your GitHub account.
3.  Click "New app" and select your repository, branch, and the main file (`app.py`).

### ngrok

For temporary sharing or demos, you can use ngrok to create a public URL for your locally running app.

1.  Make sure your Streamlit app is running.
2.  Open a new terminal and run:
    ```bash
    ngrok http 8501
    ```
3.  Copy the public URL provided in the terminal and share it with others.