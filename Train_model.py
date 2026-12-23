import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load dataset
dataset = pd.read_csv("train.csv")

# 2. Select features and target
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

X = dataset[features].copy()
y = dataset["Survived"]

# 3. Handle missing values
X["Age"] = X["Age"].fillna(X["Age"].median())
X["Embarked"] = X["Embarked"].fillna(X["Embarked"].mode()[0])

# 4. Convert categorical data
X = pd.get_dummies(X, columns=["Sex", "Embarked"], dtype=int)

# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 6. Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# 7. Evaluate model
y_pred = model.predict(X_test)

print("Model Evaluation")
print("-------------------------")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 8. Save model
os.makedirs("models", exist_ok=True)

model_data = {
    "model": model,
    "columns": X.columns.tolist()
}

joblib.dump(model_data, "models/titanic.joblib")

print("\nModel successfully saved!")
