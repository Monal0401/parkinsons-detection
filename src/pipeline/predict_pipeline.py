# src/pipeline/predict_pipeline.py

import os
import joblib
import numpy as np

class PredictPipeline:
    def __init__(self, model_dir="models"):
        self.model_dir = model_dir

        # Load classification artifacts
        self.cls_model = joblib.load(os.path.join(model_dir, "best_classifier_Random_Forest.joblib"))
        self.cls_scaler = joblib.load(os.path.join(model_dir, "scaler_classification.joblib"))
        self.cls_features = joblib.load(os.path.join(model_dir, "features_classification.joblib"))

        # Load regression artifacts
        self.reg_model = joblib.load(os.path.join(model_dir, "best_regressor_Random_Forest.joblib"))
        self.reg_scaler = joblib.load(os.path.join(model_dir, "scaler_regression.joblib"))
        
        # Force regression to use the SAME features as classification (8 features)
        self.reg_features = self.cls_features  

    def predict_classification(self, input_data: dict):
        """Predict Parkinson’s status (0 = Healthy, 1 = Parkinson’s)."""
        values = [input_data[feat] for feat in self.cls_features]
        scaled = self.cls_scaler.transform([values])
        pred = self.cls_model.predict(scaled)[0]
        prob = self.cls_model.predict_proba(scaled)[0][pred]
        return {"prediction": int(pred), "probability": float(prob)}

    def predict_regression(self, input_data: dict):
        """Predict total_UPDRS score using only 8 features."""
        values = [input_data[feat] for feat in self.reg_features]
        scaled = self.reg_scaler.transform([values])
        pred = self.reg_model.predict(scaled)[0]
        return {"predicted_UPDRS": float(pred)}


# ------------------ SAMPLE USAGE ------------------
if __name__ == "__main__":
    pipeline = PredictPipeline(model_dir="models")

    # 1) Predefined sample input (only 8 features)
    sample_input = {
        "MDVP:Fo(Hz)": 145.0,
        "MDVP:Jitter(%)": 0.005,
        "MDVP:Shimmer": 0.030,
        "NHR": 0.02,
        "HNR": 20.0,
        "RPDE": 0.45,
        "DFA": 0.65,
        "PPE": 0.20
    }

    print("🔹 Running with predefined sample input...")
    print("Classification:", pipeline.predict_classification(sample_input))
    print("Regression:", pipeline.predict_regression(sample_input))

    # 2) Interactive input mode (ask for same 8 features)
    print("\n🔹 Or enter your own values:")
    user_input = {}
    for feat in pipeline.cls_features:  # same features for both tasks
        val = float(input(f"Enter {feat}: "))
        user_input[feat] = val

    print("Classification:", pipeline.predict_classification(user_input))
    print("Regression:", pipeline.predict_regression(user_input))
