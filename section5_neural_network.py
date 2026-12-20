"""
Section 5 | Neural Network (MLP) - predict High vs Low spending, read the confusion matrix.

Run:  python section5_neural_network.py
Needs: customer_shopping_simple_clean.csv (created in the notebook, Section 5A) next to this file.
"""
import warnings

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

# 1) Load and prepare data
df = pd.read_csv("customer_shopping_simple_clean.csv")
df = df.dropna(subset=["Age", "Review Rating", "Purchase Amount (USD)"])
X = df[["Age", "Review Rating"]]
y = (df["Purchase Amount (USD)"] >= 60).astype(int)  # 1 = High spending, 0 = Low spending

# 2) Split (stratify keeps a similar High/Low balance in train and test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3) Small neural network; the scaler is fitted on the training data only
model = make_pipeline(
    StandardScaler(),
    MLPClassifier(hidden_layer_sizes=(5,), max_iter=1000, random_state=42),
)
model.fit(X_train, y_train)

# 4) Predict and evaluate
predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, predictions))
print("Confusion Matrix:\n", confusion_matrix(y_test, predictions, labels=[0, 1]))

# 5) Compare with a baseline that always guesses the most common class
baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
print("Baseline accuracy:", accuracy_score(y_test, baseline.predict(X_test)))
