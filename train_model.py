import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import pickle

# Load dataset
data = pd.read_csv("data/diabetes.csv")

print(data.head())
# Split features and target
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

print(X.head())
print(y.head())
# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

print("Model training completed")
# Save model
with open("model/diabetes_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model saved successfully")


