!pip install yfinance
!pip install pmdarima
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from pmdarima import auto_arima
data1 = yf.download("TATAPOWER.NS", start="2010-01-01", end="2019-01-01", interval="1mo")
data1 = data1[['Close']]
data1.dropna(inplace=True)
data1.head()
plt.figure(figsize=(12,5))
plt.plot(data1['Close'], label="Tata Power Price (2010–2018)")
plt.title("Tata Power — Monthly Price Trend (2010–2018)")
plt.xlabel("Year")
plt.ylabel("Closing Price")
plt.legend()
plt.show()
model1 = auto_arima(data1['Close'], seasonal=False, trace=True)

forecast_overlap = model1.predict_in_sample()

plt.figure(figsize=(12,5))
plt.plot(data1['Close'], label="Actual")
plt.plot(data1.index, forecast_overlap, label="ARIMA Predicted")
plt.title("ARIMA Overlap Forecast vs Actual Price (2010–2018)")
plt.legend()
plt.show()
future_forecast = model1.predict(n_periods=12)
future_index = pd.date_range(start="2019-01-01", periods=12, freq="M")
future_df = pd.DataFrame(future_forecast, index=future_index, columns=['Forecast'])

plt.figure(figsize=(12,5))
plt.plot(data1['Close'], label="Actual (2010–2018)")
plt.plot(future_df, label="Forecast (2019)")
plt.title("Tata Power Price Forecast | ARIMA (2019)")
plt.legend()
plt.show()
data2 = yf.download("TATAPOWER.NS", start="2021-01-01", end="2026-01-01", interval="1mo")
data2 = data2[['Close']]
data2.dropna(inplace=True)
data2.head()
plt.figure(figsize=(12,5))
plt.plot(data2['Close'], label="Tata Power Price (2021–2025)")
plt.title("Tata Power — Monthly Price Trend (2021–2025)")
plt.xlabel("Year")
plt.ylabel("Closing Price")
plt.legend()
plt.show()
model2 = auto_arima(data2['Close'], seasonal=False, trace=True)

overlap2 = model2.predict_in_sample()

plt.figure(figsize=(12,5))
plt.plot(data2['Close'], label="Actual")
plt.plot(data2.index, overlap2, label="Predicted")
plt.title("ARIMA Overlap Forecast vs Actual (2021–2025)")
plt.legend()
plt.show()
forecast_future2 = model2.predict(n_periods=12)
future_index2 = pd.date_range(start="2026-01-01", periods=12, freq="M")
future_df2 = pd.DataFrame(forecast_future2, index=future_index2, columns=['Forecast'])

plt.figure(figsize=(12,5))
plt.plot(data2['Close'], label="Actual (2021–2025)")
plt.plot(future_df2, label="Forecast (2026)")
plt.title("Tata Power Price Forecast | ARIMA (2026)")
plt.legend()
plt.show()
