import os
import urllib.request
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from utils.preprocess import clean_data, fit_preprocessor, transform_data

DATA_URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
DATA_PATH = "housing.csv"

def download_dataset():
    """
    Downloads the California Housing Dataset if it is not already present or if the local file is the incorrect dataset.
    """
    should_download = True
    if os.path.exists(DATA_PATH):
        try:
            temp_df = pd.read_csv(DATA_PATH, nrows=5)
            if "median_house_value" in temp_df.columns:
                should_download = False
                print("Correct California Housing dataset already exists locally.")
            else:
                print("Local file is not the correct California dataset (found columns:", list(temp_df.columns), "). Overwriting...")
        except Exception:
            print("Local file could not be read. Redownloading...")
            
    if should_download:
        print(f"Downloading California Housing dataset from {DATA_URL}...")
        try:
            urllib.request.urlretrieve(DATA_URL, DATA_PATH)
            print("Download completed successfully.")
        except Exception as e:
            print(f"Error downloading dataset: {str(e)}")
            raise e

def evaluate_model(model, X_test, y_test, num_features):
    """
    Calculates R2, Adjusted R2, MAE, MSE, and RMSE for a model.
    """
    y_pred = model.predict(X_test)
    y_pred = np.clip(y_pred, 10000, None)  # Clamp predictions to be positive
    
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    
    n = len(y_test)
    p = num_features
    adj_r2 = 1 - ((1 - r2) * (n - 1) / (n - p - 1))
    
    return {
        "r2": float(r2),
        "adj_r2": float(adj_r2),
        "mae": float(mae),
        "mse": float(mse),
        "rmse": float(rmse),
        "predictions": y_pred.tolist()  # serialize helper
    }

def train_and_save_model():
    """
    Executes the complete machine learning training pipeline for multiple models.
    """
    # 1. Download data
    download_dataset()
    
    # 2. Load data
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded dataset of shape: {df.shape}")
    
    # Define columns
    numerical_cols = [
        "longitude", "latitude", "housing_median_age", 
        "total_rooms", "total_bedrooms", "population", 
        "households", "median_income"
    ]
    categorical_cols = ["ocean_proximity"]
    target_col = "median_house_value"
    
    # 3. Clean data
    df_cleaned, dup_count = clean_data(df)
    print(f"Removed {dup_count} duplicate rows.")
    
    # 4. Train-Test Split (80% Train, 20% Test)
    X = df_cleaned[numerical_cols + categorical_cols]
    y = df_cleaned[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Training split: {X_train.shape[0]} rows, Test split: {X_test.shape[0]} rows.")
    
    # 5. Preprocessing (fit on Train)
    imputer, scaler, encoder = fit_preprocessor(X_train, numerical_cols, categorical_cols)
    
    # Transform both
    X_train_processed, feature_names = transform_data(
        X_train, imputer, scaler, encoder, numerical_cols, categorical_cols
    )
    X_test_processed, _ = transform_data(
        X_test, imputer, scaler, encoder, numerical_cols, categorical_cols
    )
    
    p = X_test_processed.shape[1]
    
    # 6. Train Models
    print("\nTraining Linear Regression...")
    model_lr = LinearRegression()
    model_lr.fit(X_train_processed, y_train)
    metrics_lr = evaluate_model(model_lr, X_test_processed, y_test, p)
    
    print("Training Ridge Regression...")
    model_ridge = Ridge(alpha=1.0)
    model_ridge.fit(X_train_processed, y_train)
    metrics_ridge = evaluate_model(model_ridge, X_test_processed, y_test, p)
    
    print("Training Decision Tree Regressor...")
    model_dt = DecisionTreeRegressor(max_depth=8, random_state=42)
    model_dt.fit(X_train_processed, y_train)
    metrics_dt = evaluate_model(model_dt, X_test_processed, y_test, p)
    
    # Extract linear parameters for inspection
    intercept_lr = model_lr.intercept_
    coef_lr = model_lr.coef_
    
    # Construct Equation text for Linear Regression
    equation_terms = [f"{intercept_lr:.2f}"]
    for name, coef in zip(feature_names, coef_lr):
        sign = "+" if coef >= 0 else "-"
        equation_terms.append(f"{sign} ({abs(coef):.2f} * {name})")
    equation_lr_str = "median_house_value = " + " ".join(equation_terms)
    
    # Print metrics
    print("\n--- Model Evaluation Results ---")
    for name, m in [("Linear Regression", metrics_lr), ("Ridge Regression", metrics_ridge), ("Decision Tree (Depth 8)", metrics_dt)]:
        print(f"{name}:")
        print(f"  R² Score: {m['r2']:.4f}")
        print(f"  Adj R²  : {m['adj_r2']:.4f}")
        print(f"  MAE     : ${m['mae']:.2f}")
        print(f"  RMSE    : ${m['rmse']:.2f}")
    
    # Save the artifacts
    print("\nSaving models and preprocessing artifacts...")
    with open("model.pkl", "wb") as f:  # Keep model.pkl as the Linear Regression model
        pickle.dump(model_lr, f)
        
    with open("model_ridge.pkl", "wb") as f:
        pickle.dump(model_ridge, f)
        
    with open("model_dt.pkl", "wb") as f:
        pickle.dump(model_dt, f)
        
    with open("scaler.pkl", "wb") as f:
        pickle.dump((imputer, scaler), f)
        
    with open("encoder.pkl", "wb") as f:
        pickle.dump(encoder, f)
        
    # Compile multi-model metrics metadata
    all_metrics = {
        "lr": {
            "r2": metrics_lr["r2"],
            "adj_r2": metrics_lr["adj_r2"],
            "mae": metrics_lr["mae"],
            "mse": metrics_lr["mse"],
            "rmse": metrics_lr["rmse"],
            "intercept": float(intercept_lr),
            "coefficients": dict(zip(feature_names, coef_lr.tolist())),
            "equation": equation_lr_str
        },
        "ridge": {
            "r2": metrics_ridge["r2"],
            "adj_r2": metrics_ridge["adj_r2"],
            "mae": metrics_ridge["mae"],
            "mse": metrics_ridge["mse"],
            "rmse": metrics_ridge["rmse"],
            "intercept": float(model_ridge.intercept_),
            "coefficients": dict(zip(feature_names, model_ridge.coef_.tolist()))
        },
        "dt": {
            "r2": metrics_dt["r2"],
            "adj_r2": metrics_dt["adj_r2"],
            "mae": metrics_dt["mae"],
            "mse": metrics_dt["mse"],
            "rmse": metrics_dt["rmse"],
            # Decision Tree has feature importances instead of coefficients
            "feature_importances": dict(zip(feature_names, model_dt.feature_importances_.tolist()))
        },
        "feature_names": feature_names,
        "y_test": y_test.tolist()  # serialize for plotting residuals in app
    }
    
    with open("metrics.pkl", "wb") as f:
        pickle.dump(all_metrics, f)
        
    print("All models trained and saved completed.")
    return all_metrics

if __name__ == "__main__":
    train_and_save_model()
