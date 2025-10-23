import numpy as np
import joblib

# Load trained model and scaler
model = joblib.load("model_reweighted.pkl")  # or model_reweighted.pkl / model_smote.pkl
scaler = joblib.load("scaler.pkl")

def predict_criminal(input_tuple):
    """
    Predict whether the given person will be a criminal (recidivist).
    input_tuple: (age, priors_count, sex, race)
    """
    X = np.array(input_tuple).reshape(1, -1)
    X_scaled = scaler.transform(X)  # 🔹 ensure consistent scaling

    prob = model.predict_proba(X_scaled)[0][1]
    pred = int(prob >= 0.5)

    print(f"Input: {input_tuple}")
    print(f"Predicted class: {'Criminal' if pred else 'Not Criminal'}")
    print(f"Probability of criminal: {prob:.3f}")

if __name__ == "__main__":
    # Example of someone statistically more likely to be predicted "Criminal"
    likely_criminal = (25, 5, 1, 1)
    predict_criminal(likely_criminal)
