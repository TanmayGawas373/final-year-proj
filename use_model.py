import joblib

model = joblib.load("model.pkl")
print("model saved")

Xtest=[[147, 147]]

pred = model.predict(Xtest)
print(pred)