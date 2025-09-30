##main.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

#models
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import LSTM, Dense
from sklearn.metrics import mean_absolute_error, mean_squared_error
import datetime


#load dataset
df=pd.read_csv("stock_details_5_years.csv")

#dataset overview
print(f"\n Dataset loaded with {df.shape[0]} rows and {df.shape[1]} columns.\n")
print("Column names:",df.columns.tolist())

df_10k=df.head(10000)
df_10k.to_csv("first_10k_rows.csv", index=False)
print("\n first 10000 rows saved to 'first_10k_rows.csv'")
print("Loaded dataset and saved first 10k rows.")


df['Date']=pd.to_datetime(df['Date'])
df=df.sort_values('Date')
df.set_index('Date', inplace=True)

#plot the stock prices
plt.figure(figsize=(14,6))
plt.plot(df['Close'],label='Close Price')
plt.title ("Stock price")
plt.xlabel("Date")
plt.ylabel("price")
plt.legend()
plt.show()
print("Checkpoint 1: Initial plot displayed.")

##ARIMA
print("\n Running ARIMA Model...")
model_arima= ARIMA(df['Close'], order=(5,1,0))
arima_result= model_arima.fit()
forecast_arima= arima_result.forecast(steps=30)
print("ARIMA FORECAST:\n", forecast_arima)

##save arima forecasst to csv
arima_forecast_df=forecast_arima.reset_index()
arima_forecast_df.columns=['Date', 'ARIMA_FORECAST']
arima_forecast_df.to_csv('arima_forecast.csv',index=False)
print("Saved ARIMA forecast to 'arima_forecast.csv'")
print("Completed ARIMA model and saved forecast.")
print("Checkpoint 2: ARIMA done.")

##plot ARIMA 
plt.figure(figsize=(12,10))
plt.plot(df.index, df['Close'], label="Actual Price")
plt.plot(pd.date_range(start=df.index[-1] + pd.Timedelta(days=1), periods=30),forecast_arima.values, label="ARIMA Forecast", color="red")
plt.legend()
plt.title("ARIMA Forecast")
plt.show()

##SARIMA
print("\n Running SARIMA MODEL..")
sarima_data= df['Close'].dropna().iloc[:1000]
model_sarima= SARIMAX(sarima_data, order=(1, 1, 1), seasonal_order=(1,1,1,12))
sarima_result= model_sarima.fit(disp=False)
forecast_sarima = sarima_result.forecast(steps=30)
print("SARIMA FORESCAST:\n", forecast_sarima)

##sarima forecast to csv
sarima_forecast_df = forecast_sarima.reset_index()
sarima_forecast_df.columns=['Date', 'SARIMA_FORECAST']
sarima_forecast_df.to_csv('sarima_forecast.csv',index=False)
print("Saved SARIMA forecast to 'sarima_forecast.csv'")
print("Completed SARIMA model and saved forecast.")
print("Checkpoint 3: SARIMA done.")

plt.figure()
forecast_sarima.plot(title="SARIMA Forecast")
plt.show()

##prophet
print("\n Running Prophet model...")
possible_date_cols = ['Date', 'date', 'datetime', 'DATE', 'Datetime']
date_col = None
for col in df.reset_index().columns:  # Reset index to check all original columns
    if col in possible_date_cols:
        date_col = col
        break
if not date_col:
    raise KeyError(" No valid date column found for Prophet.")

df_prophet = df.reset_index()[[date_col, 'Close']].copy()
df_prophet.columns = ['ds', 'y']
df_prophet['ds'] = pd.to_datetime(df_prophet['ds'],utc=True).dt.tz_localize(None)


model_prophet= Prophet()
model_prophet.fit(df_prophet)

future= model_prophet.make_future_dataframe(periods=30)
forecast_prophet= model_prophet.predict(future)

#prophet forecast
forecast_prophet[['ds', 'yhat']].to_csv('prophet_forecast.csv', index=False)
print("Saved prophet forecast to prophet_forecast.csv")
print("Completed Prophet model and saved forecast.")
print("Checkpoint 4: Prophet done.")

model_prophet.plot(forecast_prophet)
plt.title("Prophet Forecast")
plt.show()

#LSTM

print("\nRunning LSTM Model..")
scaler = MinMaxScaler()
scaled_data= scaler.fit_transform(df[['Close']])

X,y =[], []

for i in range(60, len(scaled_data)):
    X.append(scaled_data[i-60:i])
    y.append(scaled_data[i,0])

X, y= np.array(X), np.array(y)
X_train, y_train= X, y
X_train= X_train.reshape(X_train.shape[0], X_train.shape[1], 1)

model_lstm= Sequential()
model_lstm.add(LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], 1)))
model_lstm.add(LSTM(units=50))
model_lstm.add(Dense(1))
model_lstm.compile(optimizer='adam', loss='mean_squared_error')
model_lstm.fit(X_train, y_train, epochs=3, batch_size=32, verbose=1)

#forecast
last_60_days=scaled_data[-60:].reshape(1, 60, 1)
lstm_predictions=[]
for _ in range(30):
    pred=model_lstm.predict(last_60_days)[0]
    lstm_predictions.append(pred)
    last_60_days=np.append(last_60_days[:,1:,:], [[pred]],axis=1)

lstm_predictions=scaler.inverse_transform(np.array(lstm_predictions).reshape(-1,1))

##lstm forecast
last_date=df.index[-1]
forecast_dates= pd.date_range(start=last_date + pd.Timedelta(days=1), periods=30)


lstm_forecast_df= pd.DataFrame({
    'Date': forecast_dates,
    'LSTM_forecast': lstm_predictions.flatten()
})
lstm_forecast_df.to_csv('lstm_forecast.csv',index=False)
print("Saved LSTM forecast to 'lstm_forecast.csv")
print("Completed LSTM model and saved forecast.")
print("Checkpoint 5: LSTM done.")

close_col= 'Close'

##plot lstm forecast
plt.figure(figsize=(12,6))
plt.plot(np.arange(len(df)), df[close_col], label="Actual")
plt.plot(np.arange(len(df), len(df)+30), lstm_predictions, label="LSTM Forecast")
plt.legend()
plt.title("LSTM Forecast")
plt.show()

##evaluation function ##here MAE AND RMSE USED 
def evaluate(y_true, y_pred, model_name="Model"):
    mae=mean_absolute_error(y_true, y_pred)
    rmse=np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"{model_name} ->MAE:{mae:.2f}, RMSE:{rmse:.2f}")

## Evaluate last 30 actual values vs forecasted 
true_values = df['Close'][-30:].values

print("\n Model Evaluation Metrics:")
evaluate(true_values, forecast_arima.values, model_name="ARIMA")
evaluate(true_values, forecast_sarima.values, model_name="SARIMA")
evaluate(true_values, forecast_prophet['yhat'][-30:].values, model_name="Prophet")
evaluate(true_values, lstm_predictions.flatten(), model_name="LSTM")


print("\nScript finished successfully.") 
print("Checkpoint 6:  Evaluation done.")