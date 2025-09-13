import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, roc_auc_score

# Example dataset (replace with your NH_indices.csv if available)
X, y = make_classification(n_samples=1000, n_features=20, n_informative=2, n_redundant=10, random_state=42)
df = pd.DataFrame(X, columns=[f'Feature_{i}' for i in range(X.shape[1])])
df['Target'] = y

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Logistic regression model
model = LogisticRegression(solver='liblinear', random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# Metrics
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_proba)
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)

print(f'Accuracy: {accuracy:.2f}')
print(f'ROC AUC Score: {roc_auc:.2f}')

# Plot confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.savefig('confusion_matrix.png', dpi=300)
plt.show()

# Plot ROC Curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'ROC Curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.savefig('roc_curve.png', dpi=300)
plt.show()

# Descriptor labels (replace or adjust order as per your dataset)
descriptor_labels = [
    "Bi-Zagreb", "Tri-Zagreb", "Harm-Geom", "Sum-Conn", "Recip-Randic",
    "Zagreb-1", "Zagreb-2", "Forgotten", "Atom-Bond Conn", "Randic",
    "Geom-Arith", "Harmonic", "Sombor", "Geom-Harm", "Geom-Bi-Zagreb",
    "Geom-Tri-Zagreb", "Symm-Div", "Inverse Sum", "Aug-Zagreb", "Tri-Zagreb-Harm"
]

# Coefficients
coefficients = pd.DataFrame(model.coef_.T, columns=['Coefficient'], index=descriptor_labels)
coefficients = coefficients.sort_values(by='Coefficient')

plt.figure(figsize=(12, 10))
coefficients.plot(kind='barh', legend=False)
plt.xlabel('Coefficient Value')
plt.ylabel('Descriptor')
plt.title('Logistic Regression Coefficients')
plt.savefig('logistic_regression_coefficients.png', dpi=300)
plt.show()
