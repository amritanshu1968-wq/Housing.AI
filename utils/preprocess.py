import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

def load_data(file_path):
    """
    Load dataset from csv file.
    """
    try:
        df = pd.read_csv(file_path)
        return df
    except Exception as e:
        raise IOError(f"Error loading file {file_path}: {str(e)}")

def clean_data(df):
    """
    Clean data: remove duplicates and handle basic sanity checks.
    """
    df_cleaned = df.copy()
    # Remove duplicates
    duplicate_count = df_cleaned.duplicated().sum()
    if duplicate_count > 0:
        df_cleaned = df_cleaned.drop_duplicates()
    
    return df_cleaned, duplicate_count

def fit_preprocessor(df, numerical_cols, categorical_cols):
    """
    Fit SimpleImputer, StandardScaler, and OneHotEncoder on training data.
    Returns:
        imputer (SimpleImputer): fitted imputer for numerical cols
        scaler (StandardScaler): fitted scaler for numerical cols
        encoder (OneHotEncoder): fitted encoder for categorical cols
    """
    # Imputer for numerical columns (handling missing values, e.g. total_bedrooms)
    imputer = SimpleImputer(strategy='median')
    imputer.fit(df[numerical_cols])
    
    # Scale numerical features
    imputed_num = imputer.transform(df[numerical_cols])
    scaler = StandardScaler()
    scaler.fit(imputed_num)
    
    # Encode categorical features
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    encoder.fit(df[categorical_cols])
    
    return imputer, scaler, encoder

def transform_data(df, imputer, scaler, encoder, numerical_cols, categorical_cols):
    """
    Apply fitted imputer, scaler, and encoder to input data.
    Returns:
        X_processed (np.ndarray): combined preprocessed numerical and encoded categorical features
        feature_names (list): list of preprocessed feature names
    """
    # Impute and scale numerical features
    num_data = df[numerical_cols]
    num_imputed = imputer.transform(num_data)
    num_scaled = scaler.transform(num_imputed)
    
    # Encode categorical features
    cat_data = df[categorical_cols]
    cat_encoded = encoder.transform(cat_data)
    
    # Combine processed features
    X_processed = np.hstack((num_scaled, cat_encoded))
    
    # Get feature names
    cat_names = encoder.get_feature_names_out(categorical_cols).tolist()
    feature_names = list(numerical_cols) + cat_names
    
    return X_processed, feature_names
