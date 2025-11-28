!pip install --quiet gradio yfinance tensorflow scikit-learn pandas numpy matplotlib

import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gradio as gr
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from datetime import datetime, timedelta
import math

#Training function
def train_model(crypto="BTC-USD", start_date="2020-01-01"):
    data = yf.download(crypto, start=start_date, end=datetime.today(), progress=False)
    if data.empty:
        return None, None, None

    close_prices = data["Close"].values.reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(close_prices)

    train_size = int(len(scaled_data) * 0.8)
    train_data, test_data = scaled_data[:train_size], scaled_data[train_size - 60:]

    #Prepare training data
    x_train, y_train = [], []
    for i in range(60, len(train_data)):
        x_train.append(train_data[i-60:i, 0])
        y_train.append(train_data[i, 0])
    x_train, y_train = np.array(x_train), np.array(y_train)
    x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

    #Build LSTM model
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(x_train.shape[1], 1)),
        LSTM(50, return_sequences=False),
        Dense(25),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    model.fit(x_train, y_train, batch_size=32, epochs=3, verbose=0)

    return model, scaler, data


#MODEL CACHE
models = {}
def get_model_for_coin(coin):
    if coin not in models:
        model, scaler, data = train_model(coin)
        models[coin] = (model, scaler, data)
    return models[coin]


#PREDICTION FUNCTION
def predict_crypto(crypto, predict_days, predict_months, predict_years):
    try:

        predict_days+=predict_months*30+predict_years*365

        model, scaler, data = get_model_for_coin(crypto)
        if model is None or data is None:
            return "❌ Error: Could not train model or fetch data.", None, None

        close_prices = data["Close"].values.reshape(-1, 1)
        scaled_data = scaler.transform(close_prices)

        #Create test data for evaluation
        train_size = int(len(scaled_data) * 0.8)
        test_data = scaled_data[train_size - 60:]
        x_test, y_test = [], []
        for i in range(60, len(test_data)):
            x_test.append(test_data[i-60:i, 0])
            y_test.append(test_data[i, 0])
        x_test, y_test = np.array(x_test), np.array(y_test)
        x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))

        #Evaluate accuracy
        predictions_scaled = model.predict(x_test, verbose=0)
        predictions = scaler.inverse_transform(predictions_scaled)
        actual_prices = scaler.inverse_transform(y_test.reshape(-1, 1))
        rmse = math.sqrt(mean_squared_error(actual_prices, predictions))
        mean_actual = np.mean(actual_prices)
        accuracy = 100 - (rmse / mean_actual * 100)
        accuracy = max(0, min(accuracy, 100))

        #Predict future prices
        input_seq = scaled_data[-60:].copy()
        future_preds_scaled = []
        for _ in range(int(predict_days)):
            pred = model.predict(input_seq.reshape(1, 60, 1), verbose=0)
            future_preds_scaled.append(pred[0, 0])
            input_seq = np.append(input_seq[1:], pred)

        predicted_future = scaler.inverse_transform(np.array(future_preds_scaled).reshape(-1, 1)).flatten()
        future_dates = [data.index[-1] + timedelta(days=i+1) for i in range(int(predict_days))]

        #PLOT
        plt.figure(figsize=(10, 5))
        plt.plot(data.index[-120:], data["Close"].tail(120), label="Past Prices", color="#1d50a3")
        plt.plot(future_dates, predicted_future, label="Predicted Future", color="#ff5500", linestyle="dashed")
        plt.title(f"{crypto} Price Prediction ({predict_days} Days Ahead)", fontsize=13, fontweight='bold')
        plt.xlabel("Date")
        plt.ylabel("Price (USD)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("prediction_plot.png")
        plt.close()

        last_price = float(data["Close"].iloc[-1])
        predicted_last = float(predicted_future[-1])


        summary = (
            f"📊 **Model Summary for {crypto}:**\n"
            f"- Last Known Price: **${last_price:.2f}**\n"
            f"- Predicted Price after {predict_days} days: **${predicted_last:.2f}**\n"
            f"- Model RMSE (Error): **{rmse:.4f}**\n"
            f"- Model Accuracy: **{accuracy:.2f}%**\n"
            f"- Data Used: **2020 → {datetime.today().strftime('%Y-%m-%d')}**"
        )

        return summary, "prediction_plot.png", data.tail(10)

    except Exception as e:
        return f"⚠️ Error: {str(e)}", None, None


#GRADIO UI
iface = gr.Interface(
    fn=predict_crypto,
    inputs=[
        gr.Dropdown(["BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD", "DOGE-USD"], label="Select Cryptocurrency"),
        gr.Slider(0, 30, step=1, label="Days to Predict (0–30)"),
        gr.Slider(0, 11, step=1, label="Months to Predict (0–11)"),
        gr.Slider(0, 2, step=1, label="Years to Predict (0–2)")
    ],
    outputs=[
        gr.Markdown(label="Model Summary"),
        gr.Image(label="Prediction Graph"),
        gr.Dataframe(label="Recent Price Data"),
    ],
    title="📈 Cryptocurrency Price Predictor (LSTM Model)",
    description="Predicts future cryptocurrency prices using an LSTM neural network trained individually on each coin’s historical data. Displays accuracy, RMSE, and a visual comparison of predicted trends.",
    # theme="gradio/soft"
)

iface.launch(share=True)
