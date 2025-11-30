import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import joblib

class MLTrainer:
    def __init__(self):
        self.models = {
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1),
            "XGBoost": XGBRegressor(n_estimators=50, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1)
        }
        self.results = {}
        self.best_model = None

    def train_and_evaluate(self, X, y):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        best_r2 = -float('inf')
        
        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            r2 = r2_score(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, y_pred)
            
            self.results[name] = {
                "R2 Score": r2,
                "MSE": mse,
                "RMSE": rmse,
                "MAE": mae
            }
            
            if r2 > best_r2:
                best_r2 = r2
                self.best_model = model
                
        # Store predictions for the best model for visualization
        if self.best_model:
            best_model_name = [name for name, model in self.models.items() if model == self.best_model][0]
            y_pred_best = self.best_model.predict(X_test)
            return self.results, y_test, y_pred_best, best_model_name
            
        return self.results, None, None, None

    def predict(self, X):
        if not self.best_model:
            raise ValueError("Model not trained yet")
        return self.best_model.predict(X)
