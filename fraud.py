import pandas as pd

# Load dataset
data = pd.read_csv("creditcard.csv")

# Show column names
print(data.columns)

# Show first rows
print(data.head())
from sklearn.model_selection import train_test_split

# Features and Target
X = data.drop("is_fraud", axis=1)
y = data["is_fraud"]

print(X.shape)
print(y.shape)
from sklearn.model_selection import train_test_split

# Features and Target
X = data.drop("is_fraud", axis=1)
y = data["is_fraud"]

print(X.shape)
print(y.shape)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Features and target
X = data.drop("is_fraud", axis=1)
y = data["is_fraud"]

# Convert text columns to numeric
X = pd.get_dummies(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

print("Model Training Completed")

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
from sklearn.metrics import classification_report, confusion_matrix

print("Accuracy:", accuracy)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))