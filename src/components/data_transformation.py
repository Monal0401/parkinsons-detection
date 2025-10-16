import joblib
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class DataTransformation:
    def __init__(self, save_dir="models"):
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

    def transform_classification(self, df):
        """Transform dataset for classification (Parkinson's detection)."""
        X = df.drop(columns=["status"])
        y = df["status"]

        # Select only important features (manual feature selection)
        selected_features = [
            "MDVP:Fo(Hz)", "MDVP:Jitter(%)", "MDVP:Shimmer", 
            "NHR", "HNR", "RPDE", "DFA", "PPE"
        ]
        X = X[selected_features]

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Scaling
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Save scaler + selected features
        joblib.dump(scaler, os.path.join(self.save_dir, "scaler_classification.joblib"))
        joblib.dump(selected_features, os.path.join(self.save_dir, "features_classification.joblib"))
        print("💾 Saved classification scaler and selected features")

        return X_train_scaled, X_test_scaled, y_train, y_test, scaler, selected_features

    def transform_regression(self, df):
        """Transform dataset for regression (UPDRS prediction)."""
        X = df.drop(columns=["total_UPDRS"])
        y = df["total_UPDRS"]

        # Automatically pick top 8 features by absolute correlation with target
        corr = df.corr()["total_UPDRS"].abs().sort_values(ascending=False)
        top_features = corr.index[1:9].tolist()  # skip 'total_UPDRS' itself

        X = X[top_features]

        # Train-test split
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Scaling
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Save scaler + selected features
        joblib.dump(scaler, os.path.join(self.save_dir, "scaler_regression.joblib"))
        joblib.dump(top_features, os.path.join(self.save_dir, "features_regression.joblib"))
        print(f"💾 Saved regression scaler and top 8 selected features: {top_features}")

        return X_train_scaled, X_test_scaled, y_train, y_test, scaler, top_features

