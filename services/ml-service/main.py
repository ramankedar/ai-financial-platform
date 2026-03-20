from fastapi import FastAPI
import requests
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

app = FastAPI()

NODE_API = 'http://localhost:3000'

@app.get('/')
def home():
    return {'message': 'ML service is up and running!'}

@app.get('/analyze/{symbol}')
def analyze_stock(symbol: str):
    try:
        # 1. calling node service to get stock data
        url = f'{NODE_API}/history/{symbol}'
        response = requests.get(url)
        data = response.json()

        # 2. converting data to pandas dataframe
        df = pd.DataFrame(data)

        # 3. basic cleaning
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date')

        # 4. creating features
        df['returns'] = df['close'].pct_change()
        df['moving_avg_5'] = df['close'].rolling(window=5).mean()
        df['moving_avg_10'] = df['close'].rolling(window=10).mean()

        # 5. basic insights
        latest_price = df['close'].iloc[-1]
        avg_price = float(df['close'].mean())
        volatility = float(df['returns'].std())

        return {
            'symbol': symbol,
            'latest_price': float(latest_price),
            'average_price': float(avg_price),
            'volatility': float(volatility)
        }
    except Exception as e:
        return {'error': str(e)}
    
@app.get('/predict/{symbol}')
def predict_stock(symbol: str):
    try:
        # 1. calling node service to get stock data
        url = f'{NODE_API}/history/{symbol}'
        response = requests.get(url)
        data = response.json()

        # 2. converting data to pandas dataframe
        df = pd.DataFrame(data)

        # 3. data cleaning
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date')
    
        # 4. feature engineering
        df['returns'] = df['close'].pct_change()
        df['moving_avg_5'] = df['close'].rolling(window=5).mean()
        df['moving_avg_10'] = df['close'].rolling(window=10).mean()
        # new features
        df['volatility'] = df['returns'].rolling(window=5).std() # volatility
        df['momentum'] = df['close'] - df['close'].shift(1) # momentum
        
        # lag features
        df['lag_1'] = df['close'].shift(1)
        df['lag_2'] = df['close'].shift(2)
        df['lag_3'] = df['close'].shift(3)

        df['target'] = df['close'].shift(-1)
        df = df.dropna()

        # 5. preparing ML data
        X = df[['moving_avg_5', 'moving_avg_10', 'returns', 'volatility', 'momentum', 'lag_1', 'lag_2', 'lag_3']]
        y = df['target']
        y = y.dropna()
        # X = X.iloc[:-1] # align with y

        # train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False) # random_state=42

        # 6. training a simple model
        model = LinearRegression()
        model.fit(X_train, y_train)

        # 6. test & evaluate the model
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)

        # 7. making a prediction for the next day
        # Keep the feature names by passing a DataFrame (not a numpy array) to predict()
        latest_row = X.iloc[[-1]]  # double-brackets keeps it as a DataFrame
        prediction = model.predict(latest_row)

        return {
            'symbol': symbol,
            'predicted_next_close': float(prediction[0]),
            'model_error_mae': float(mae)
        }
    
    except Exception as e:
        return {'error': str(e)}

