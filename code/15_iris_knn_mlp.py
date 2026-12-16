"""Compare k-NN and MLP on Iris with an identical train/test split.

Run from the project root:
    python code/15_iris_knn_mlp.py
"""
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Read the Iris dataset generated/provided with this exercise.
df = pd.read_csv("data/iris.csv")
X = df[["dai_dai", "rong_dai", "dai_canh", "rong_canh"]]
y = df["nhan"]

# Both models use exactly the same stratified hold-out test set.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Standardize inside each pipeline: fit the scaler on training data only.
models = {
    "k-NN (k=5)": make_pipeline(
        StandardScaler(), KNeighborsClassifier(n_neighbors=5)
    ),
    "MLP (8 hidden neurons)": make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(8,), max_iter=3000, random_state=0
        ),
    ),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    accuracy = accuracy_score(y_test, prediction)
    print(f"{name}: accuracy = {accuracy:.3f} ({(prediction == y_test).sum()}/{len(y_test)})")
    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(y_test, prediction))
    print()
