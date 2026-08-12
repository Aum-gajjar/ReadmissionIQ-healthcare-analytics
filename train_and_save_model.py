# train_and_save_model.py
import os
import pickle
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from lightgbm import LGBMClassifier

def train_and_save():
    # 1. Load data
    data_path = Path("data/processed/cleaned_data.csv")
    if not data_path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found at {data_path}")
    
    df = pd.read_csv(data_path)
    print(f"Loaded dataset of shape {df.shape}")

    # Rename columns to match the notebook's expected names
    df = df.rename(columns={
        'time_in_hospital': 'timeinhospital',
        'number_inpatient': 'numberinpatient',
        'discharge_disposition': 'dischargedisposition',
        'readmitted_binary': 'readmittedbinary'
    })

    # 2. Filter impossible readmission categories
    impossible_keywords = ['Expired', 'Hospice', 'hospice', 'expired']
    impossible_mask = df['dischargedisposition'].astype(str).str.contains('|'.join(impossible_keywords), case=False, na=False)
    analysis_df = df.loc[~impossible_mask].copy()
    print(f"Filtered impossible discharge groups. Analysis shape: {analysis_df.shape}")

    # 3. Define features and target
    target_col = 'readmittedbinary'
    X = analysis_df.drop(columns=[target_col]).copy()
    y = analysis_df[target_col].copy()

    numeric_features = X.select_dtypes(include=['number']).columns.tolist()
    categorical_features = X.select_dtypes(exclude=['number']).columns.tolist()

    # 4. Stratified Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Split data into train {X_train.shape} and test {X_test.shape}")

    # 5. Define Transformers
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

    # 6. Define LGBM Pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            class_weight='balanced', random_state=42, verbose=-1
        ))
    ])

    # 7. Fit Pipeline
    print("Training LightGBM pipeline...")
    pipeline.fit(X_train, y_train)
    print("Training complete.")

    # 8. Save Artifacts
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    fitted_preprocessor = pipeline.named_steps['preprocessor']
    fitted_model = pipeline.named_steps['model']

    preprocessor_path = models_dir / "preprocessor.pkl"
    model_path = models_dir / "lightgbm_model.pkl"

    with open(preprocessor_path, "wb") as f:
        pickle.dump(fitted_preprocessor, f)
    
    with open(model_path, "wb") as f:
        pickle.dump(fitted_model, f)

    print(f"Saved preprocessor to {preprocessor_path} ({os.path.getsize(preprocessor_path):,} bytes)")
    print(f"Saved model to {model_path} ({os.path.getsize(model_path):,} bytes)")

if __name__ == "__main__":
    train_and_save()
