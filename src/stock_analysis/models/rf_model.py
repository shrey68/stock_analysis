import yfinance as yf
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from src.stock_analysis.models.evaluation import calculate_metrics

def fetch_and_predict(symbol: str):
    """
    Fetch history for 2 years.
    Create features: MA10, MA50, Daily Returns.
    Train RF Regressor, compute metrics.
    Return predicted_price, processed_data, mse, rmse, current_price, importances
    """
    # Fetch 2 years of data
    ticker = yf.Ticker(symbol)
    data = ticker.history(period="2y")
    
    if data.empty:
        raise ValueError(f"No data found for symbol: {symbol}")
        
    # Feature engineering
    data['MA10'] = data['Close'].rolling(window=10).mean()
    data['MA50'] = data['Close'].rolling(window=50).mean()
    data['Daily_Return'] = data['Close'].pct_change()
    
    # Target variable: next day's close price
    # predicting next day so shifting the close backward by -1
    data['Target'] = data['Close'].shift(-1)
    
    # Drop NAs
    # The last row won't have a Target, so we'll drop it from the training set
    # but keep it to predict tomorrow's price!
    train_data = data.dropna()
    
    # Ensure we still have data
    if train_data.empty:
        raise ValueError("Not enough data to calculate features.")
        
    # Set up X and y
    features = ['Close', 'MA10', 'MA50', 'Daily_Return']
    X = train_data[features]
    y = train_data['Target']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)
    
    # Train Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    # Predict on test set for evaluation
    y_pred = rf.predict(X_test)
    mse, rmse = calculate_metrics(y_test, y_pred)
    
    # Feature Importance
    importances = list(zip(features, rf.feature_importances_))
    
    # Predict next price using the most recent available data point (which was dropped from train data)
    # The last row of 'data' contains our most recent engineered features
    latest_features = data[features].iloc[-1].values.reshape(1, -1)
    predicted_price = rf.predict(latest_features)[0]
    
    current_price = data['Close'].iloc[-1]
    
    return predicted_price, data, mse, rmse, current_price, importances
