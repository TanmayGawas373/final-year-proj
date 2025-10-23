# import joblib
# from sklearn.linear_model import LogisticRegression
# from sklearn.datasets import load_iris

# X, y =load_iris(return_X_y=True)

# model = LogisticRegression()
# model.fit(X, y)

# joblib.dump(model, "model.pkl")
# print("model saved")

import joblib
from sklearn.linear_model import LinearRegression
import numpy as np

X = np.array([[1, 1], [2, 2], [3, 3], [4, 4]])
# y = 1 * x_0 + 2 * x_1 + 3
# y = np.array([[1, 2], [2, 4], [3, 6], [4, 8]])
y = np.dot(X, np.array([1, 2])) + 3
# reg = LinearRegression().fit(X, y)
# reg.score(X, y)
model = LinearRegression()
model.fit(X, y)

joblib.dump(model, "model.pkl")
print("model saved")

test = np.array([[100, 100]])
pred = model.predict(test)
print(pred)