# Route Optimization & Delivery Prediction System

A production-grade Machine Learning system that optimizes e-commerce delivery routes using real-world data from the **Olist E-Commerce Dataset**.

## Key Features
- **Real-World Data**: Automatically fetches and processes the Olist dataset (100k+ orders).
- **Machine Learning**: Trains 3 Regression Models to predict delivery duration:
    - Linear Regression (Baseline)
    - Random Forest Regressor
    - XGBoost Regressor
- **Statistical Analysis**: Compares models using R2 Score, MSE, RMSE, and MAE.
- **Route Optimization**: Solves the Vehicle Routing Problem (VRP) using **Google OR-Tools**.
- **Interactive Dashboard**: Streamlit app for model analysis and route visualization.

## Project Structure
- `data/`: Raw CSV files (auto-downloaded).
- `src/ml/`: ML training logic (`trainer.py`).
- `src/optimization/`: VRP solver (`vrp.py`).
- `src/ui/`: Streamlit dashboard (`dashboard.py`).
- `src/utils/`: Data loading and preprocessing (`loader.py`).

## Setup & Installation
1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Dashboard**:
   ```bash
   streamlit run src/ui/dashboard.py
   ```
   *Note: First run will take a minute to download the dataset.*

## Verification
Run the full system verification script:
```bash
python verify_full_system.py
```
