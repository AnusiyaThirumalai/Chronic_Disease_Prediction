print("APP FILE LOADED")
from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

FEATURES = [
    "age","bp","sg","al","su","rbc","pc","pcc","ba","bgr","bu","sc","sod","pot",
    "hemo","pcv","wc","rc","htn","dm","cad","appet","pe","ane"
]

MODELS = {
    "Naive Bayes": "models/model_nb.pkl",
    "KNN": "models/model_knn.pkl",
    "Random Forest": "models/model_rf.pkl",
    "SVM": "models/model_svm.pkl",
}

scaler = joblib.load("models/scaler.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")

# categorical encoding map
binary_map = {
    "yes": 1, "no": 0,
    "present": 1, "notpresent": 0,
    "good": 1, "poor": 0,
    "normal": 1, "abnormal": 0
}

@app.route("/", methods=["GET", "POST"])
def home():
    predictions = None

    if request.method == "POST":
        values = []
        for f in FEATURES:
            val = request.form[f].strip().lower()

            # if user enters a categorical value → auto-convert
            if val in binary_map:
                values.append(binary_map[val])
            else:
                # numeric fallback
                try:
                    values.append(float(val))
                except:
                    values.append(0)

        df = pd.DataFrame([values], columns=FEATURES)
        scaled = scaler.transform(df)

        predictions = {}
        for model_name, model_path in MODELS.items():
            model = joblib.load(model_path)
            pred_raw = model.predict(scaled)[0]
            pred = label_encoder.inverse_transform([pred_raw])[0]
            predictions[model_name] = pred

    return render_template("index.html", features=FEATURES, predictions=predictions)

if __name__ == "__main__":
    app.run(debug=True)
