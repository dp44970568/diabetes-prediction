from flask import Flask, render_template, request, send_file
import pandas as pd
import sqlite3
import os
import joblib
import numpy as np

app = Flask(__name__)

# Load saved model and preprocessing objects
model = joblib.load("model.joblib")
scaler = joblib.load("scaler.joblib")
encoder = joblib.load("onehot_encoder.joblib")

DB_FILE = "predictions.db"

# ---------- Create database table if not exists ----------
def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            Age REAL,
            BMI REAL,
            Glucose REAL,
            Gender TEXT,
            Smoker TEXT,
            FamilyHistory TEXT,
            Result TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

numeric_cols = ["Age", "BMI", "Glucose"]
categorical_cols = ["Gender", "Smoker", "FamilyHistory"]

# ---------- Home Route ----------
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        # Numeric inputs
        age = float(request.form["Age"])
        bmi = float(request.form["BMI"])
        glucose = float(request.form["Glucose"])
        X_num = np.array([[age, bmi, glucose]])

        # Categorical inputs
        gender = request.form["Gender"]
        smoker = request.form["Smoker"]
        family = request.form["FamilyHistory"]
        X_cat = np.array([[gender, smoker, family]])

        # Apply preprocessing
        X_num_scaled = scaler.transform(X_num)
        X_cat_encoded = encoder.transform(X_cat)
        X_final = np.hstack([X_num_scaled, X_cat_encoded])

        # Predict
        pred = model.predict(X_final)[0]
        result = "Diabetic" if pred == 1 else "Not Diabetic"

        # ---- Save to database ----
        conn = sqlite3.connect(DB_FILE)   # ✅ FIXED (was sqlite3.predict)
        c = conn.cursor()
        c.execute("""
            INSERT INTO predictions (Age, BMI, Glucose, Gender, Smoker, FamilyHistory, Result)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (age, bmi, glucose, gender, smoker, family, result))
        conn.commit()
        conn.close()

    return render_template("index.html", result=result)


# ---------- Records Route ----------
@app.route("/records")
def records():
    conn = sqlite3.connect(DB_FILE)   # ✅ FIXED (was sqlite3.coonect)
    df = pd.read_sql_query("SELECT * FROM predictions", conn)
    conn.close()
    return render_template(
        "records.html",
        tables=df.values.tolist(),
        columns=df.columns.tolist()
    )


# ---------- Export CSV ----------
@app.route("/export")
def export():
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql_query("SELECT * FROM predictions", conn)
    conn.close()

    csv_path = "predictions_export.csv"
    df.to_csv(csv_path, index=False)
    return send_file(csv_path, as_attachment=True)


# ---------- Run App ----------
if __name__ == "__main__":
    app.run(debug=True)
