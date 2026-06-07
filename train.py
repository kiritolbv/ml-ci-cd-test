import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
import joblib
import os

os.makedirs('model', exist_ok=True)

X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)
print(f"Accuracy: {accuracy:.4f}")

joblib.dump(model, 'model/model.pkl')
with open('model/metrics.json', 'w') as f:
    import json
    json.dump({'accuracy': accuracy}, f)
