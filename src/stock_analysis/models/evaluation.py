import numpy as np
from sklearn.metrics import mean_squared_error

def calculate_metrics(y_true, y_pred):
    """Calculate Mean Squared Error and Root Mean Squared Error."""
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    return mse, rmse
