import pickle
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

from src.preprocess import load_data, split_data
from src.train import train_with_tuning
from src.predict import predict

# 1. Load data
df = load_data("data/breast_cancer_dataset.csv")

# 2. Split
X_train, X_test, y_train, y_test = split_data(df)

# 3. Train model with tuning
model, params = train_with_tuning(X_train, y_train)

print("Best Parameters:", params)

# 4. Evaluate
y_test_pred = model.predict(X_test)

print("\nTest Accuracy:", accuracy_score(y_test, y_test_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_test_pred))

# 5. Confusion Matrix
cm = confusion_matrix(y_test, y_test_pred)

plt.figure(figsize=(4,3))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.savefig("outputs/plots/confusion_matrix.png")
plt.close()

# 6. Save model
with open("models/cancer_model.pkl", "wb") as f:
    pickle.dump(model, f)

# 7. Sample prediction
sample = X_test.iloc[0].tolist()
result = predict(model, sample, X_train.columns)

print("\nSample Prediction:", result)