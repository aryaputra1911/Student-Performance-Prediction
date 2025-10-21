#importing library
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score

#read dataset
df = pd.read_csv(r"c:\Users\ARYA\My Learning\linear regression excercise\Student_Performance.csv")
df['Extracurricular Activities'] = df['Extracurricular Activities'].map({'Yes': 1, 'No': 0})
X= df.drop("Performance Index", axis=1)
y = df["Performance Index"]

#dataset info
print(df.info())
print(df.describe())

#viewing the correlation
sns.pairplot(df, vars=["Hours Studied","Previous Scores","Extracurricular Activities", "Sleep Hours", "Sample Question Papers Practiced", "Performance Index" ])
plt.show()

#check missing value
print("missing value :\n", df.isnull().sum())

#split data
X_train, X_test, y_train, y_test =train_test_split(X, y , test_size=0.2, random_state=42)

#fit the data
model = LinearRegression()
model.fit(X_train, y_train)

#make the prediction
y_pred = model.predict(X_test)

#print coefficienta
print("slope :", model.coef_)
print("intercept :", model.intercept_)

# visualisasi the result
plt.scatter(y_test, y_pred, color="blue")
max_val = max(y_test.max(), y_pred.max())
min_val = min(y_test.min(), y_pred.min())
plt.plot([min_val, max_val], [min_val, max_val], color="red", linestyle='--', label='Ideal Prediction (y=x)')
plt.title("Actual Performance Index vs. Predicted Performance Index")
plt.xlabel("Actual Performance Index ($y_{test}$)")
plt.ylabel("Predicted Performance Index ($y_{pred}$)")
plt.legend()
plt.grid(True)
plt.show()

#evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("MSE :", mse)
print("R-Squared :", r2)