import pickle
import pandas as pd
import numpy as np

def load_ml_artifacts(model_path="model.pkl", scaler_path="scaler.pkl", encoder_path="encoder.pkl"):
    """
    Load a pickled model and preprocessing artifacts.
    """
    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        with open(scaler_path, 'rb') as f:
            imputer, scaler = pickle.load(f)
        with open(encoder_path, 'rb') as f:
            encoder = pickle.load(f)
        return model, imputer, scaler, encoder
    except Exception as e:
        raise FileNotFoundError(f"Error loading ML artifacts: {str(e)}. Please run train_model.py first.")

def predict_price(model, imputer, scaler, encoder, input_data, numerical_cols, categorical_cols):
    """
    Predicts house price for given input data and calculates feature contributions.
    """
    # Convert input to DataFrame
    df_input = pd.DataFrame([input_data])
    
    # Extract numerical and categorical features
    num_data = df_input[numerical_cols]
    cat_data = df_input[categorical_cols]
    
    # Impute and scale numerical data
    num_imputed = imputer.transform(num_data)
    num_scaled = scaler.transform(num_imputed)
    
    # Encode categorical data
    cat_encoded = encoder.transform(cat_data)
    
    # Combine features
    X_processed = np.hstack((num_scaled, cat_encoded))
    
    # Get feature names after encoding
    cat_names = encoder.get_feature_names_out(categorical_cols).tolist()
    feature_names = list(numerical_cols) + cat_names
    
    # Make prediction
    predicted_price = model.predict(X_processed)[0]
    
    # Restrict predicted price to be positive (prices can't be negative)
    if predicted_price < 10000:
        predicted_price = 10000.0
        
    # Calculate local explanations (Explainable AI) if model has coefficients
    explanations = {}
    if hasattr(model, "coef_"):
        # Element-wise product of input values and regression coefficients
        contribs = X_processed[0] * model.coef_
        for name, contrib in zip(feature_names, contribs):
            explanations[name] = float(contrib)
            
    # Calculate confidence message based on Z-scores of numerical inputs
    z_scores = []
    outlier_features = []
    
    for i, col in enumerate(numerical_cols):
        val = num_data[col].values[0]
        mean = scaler.mean_[i]
        std = np.sqrt(scaler.var_[i])
        z = abs((val - mean) / std) if std > 0 else 0
        z_scores.append(z)
        if z > 3:
            outlier_features.append(col.replace("_", " ").title())
            
    if len(outlier_features) > 0:
        confidence_msg = (
            f"⚠️ Caution: Prediction has lower confidence. The input for "
            f"{', '.join(outlier_features)} is unusual or represents extreme values compared to the training dataset."
        )
        confidence_type = "warning"
    else:
        confidence_msg = "✅ High Confidence: Input parameters are well within normal historical distribution ranges."
        confidence_type = "success"
        
    return float(predicted_price), explanations, confidence_msg, confidence_type
