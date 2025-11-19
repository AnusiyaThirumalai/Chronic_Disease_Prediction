import pandas as pd
import joblib

FEATURES = [
    "age","bp","sg","al","su","rbc","pc","pcc","ba","bgr","bu","sc","sod","pot",
    "hemo","pcv","wc","rc","htn","dm","cad","appet","pe","ane"
]

model_files = {
    "Naive Bayes": "models/model_nb.pkl",
    "KNN": "models/model_knn.pkl",
    "Random Forest": "models/model_rf.pkl",
    "SVM": "models/model_svm.pkl",
}

scaler = joblib.load("models/scaler.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")

# example test input
input_data = {
    "age": 48, "bp": 80, "sg": 1.02, "al": 1, "su": 0,
    "rbc": 1, "pc": 0, "pcc": 0, "ba": 0,
    "bgr": 121, "bu": 36, "sc": 1.2, "sod": 137, "pot": 4.2,
    "hemo": 15.2, "pcv": 44, "wc": 7800, "rc": 5.2,
    "htn": 0, "dm": 0, "cad": 0, "appet": 1, "pe": 0, "ane": 0
}

df = pd.DataFrame([[input_data[f] for f in FEATURES]], columns=FEATURES)
scaled = scaler.transform(df)

for name, file in model_files.items():
    model = joblib.load(file)
    pred_raw = model.predict(scaled)[0]
    pred = label_encoder.inverse_transform([pred_raw])[0]
    print(f"{name}: {pred}")
