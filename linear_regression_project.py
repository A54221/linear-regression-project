# Step 1: Libraries import
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

hours = np.array([1, 2, 3, 4, 5, 6, 7, 8]).reshape(-1, 1)

marks = np.array([35, 40, 50, 60, 65, 70, 75, 85])


X_train, X_test, y_train, y_test = train_test_split( hours, marks, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Actual Marks:", y_test)
print("Predicted Marks:", y_pred)


study_hours = 9
predicted_marks = model.predict([[study_hours]])
print("Predicted marks for 9 hours study:", predicted_marks[0])


plt.scatter(hours, marks, color='blue', label="Actual Data")
plt.plot(hours, model.predict(hours), color='red', label="Regression Line")
plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.title("Marks vs Hours (Linear Regression)")
plt.legend()
plt.show()
