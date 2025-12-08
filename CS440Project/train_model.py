import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

def load_data(file_path="wdbc.data"):
    df = pd.read_csv(file_path, sep=',', header=None)
    df[1] = df[1].map({'M': 1, 'B': 0})
    feature_names = ['Mean Radius', 'Mean Texture', 'Mean Perimeter']
    X = df[[2, 3, 4]].values
    y = df[1].values
    return X, y, feature_names

def train_model():
    print("=" * 55)
    print("  Breast Cancer Bayesian Classifier - Training")
    print("=" * 55)
    
    print("\n[1/5] Loading Wisconsin Breast Cancer dataset...")
    X, y, feature_names = load_data()
    print(f"      Loaded {len(X)} samples")
    print(f"      Features: {', '.join(feature_names)}")
    print(f"      Classes: {sum(y == 0)} Benign, {sum(y == 1)} Malignant")
    
    print("\n[2/5] Splitting into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      Training: {len(X_train)} samples")
    print(f"      Testing: {len(X_test)} samples")
    
    print("\n[3/5] Standardizing features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print(f"      Feature means: {np.round(scaler.mean_, 2)}")
    print(f"      Feature stds:  {np.round(scaler.scale_, 2)}")
    
    print("\n[4/5] Training Gaussian Naive Bayes classifier...")
    model = GaussianNB()
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    
    print(f"\n      Model Performance:")
    print(f"      Accuracy:   {accuracy:.2%}")
    print(f"      Precision:  {precision:.2%}")
    print(f"      Recall:     {recall:.2%}")
    print(f"      F1 Score:   {f1:.2%}")
    print(f"      ROC-AUC:    {auc:.2%}")
    
    print("\n[5/5] Saving model artifacts...")
    joblib.dump(model, 'bayesian_model.joblib')
    joblib.dump(scaler, 'scaler.joblib')
    
    metadata = {
        'feature_names': feature_names,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'n_samples': len(X),
        'n_malignant': int(sum(y == 1)),
        'n_benign': int(sum(y == 0))
    }
    joblib.dump(metadata, 'model_metadata.joblib')
    
    print("      bayesian_model.joblib")
    print("      scaler.joblib")
    print("      model_metadata.joblib")
    
    print("\n" + "=" * 55)
    print("  Training complete!")
    print("=" * 55)
    
    return model, scaler, metadata

if __name__ == "__main__":
    train_model()
