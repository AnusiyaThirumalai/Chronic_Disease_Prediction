import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import joblib
import os

print("Training started...")

CSV_PATH = "kidney_disease.csv"
TARGET = "classification"
DROP_COLS = ["id"]
OUT_MODELS_DIR = "models"

os.makedirs(OUT_MODELS_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)
df = df.drop(columns=DROP_COLS)

# categorical mapping
binary_map = {
    "yes": 1, "no": 0,
    "present": 1, "notpresent": 0,
    "good": 1, "poor": 0,
    "normal": 1, "abnormal": 0
}

cat_cols = ["rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"]

for col in cat_cols:
    df[col] = df[col].replace(binary_map)

df = df.dropna()

label_encoder = LabelEncoder()
df[TARGET] = label_encoder.fit_transform(df[TARGET])
joblib.dump(label_encoder, "models/label_encoder.pkl")

X = df.drop(TARGET, axis=1)
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, "models/scaler.pkl")

models = {
    "model_nb.pkl": GaussianNB(),
    "model_knn.pkl": KNeighborsClassifier(n_neighbors=5),
    "model_rf.pkl": RandomForestClassifier(n_estimators=200),
    "model_svm.pkl": SVC(probability=True)
}

for filename, model in models.items():
    print(f"Training {filename}...")
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, preds)
    joblib.dump(model, f"models/{filename}")
    print(f"{filename} Accuracy: {acc}")

print("Training completed! Models saved.")
