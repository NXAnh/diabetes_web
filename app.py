from flask import Flask, render_template, request, url_for
import pandas as pd
import joblib
import os

app = Flask(__name__)

model = joblib.load("model/random_forest_diabetes_model.pkl")
feature_names = joblib.load("model/feature_names.pkl")

UPLOAD_FOLDER = "static/uploads" 
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

@app.route("/")
def index():
    return render_template("index.html", active_tab="single")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = {}
        for f in feature_names:
            data[f] = float(request.form.get(f, 0))

        X = pd.DataFrame([data])
        proba = model.predict_proba(X)[0][1]

        # Logic phân loại
        if proba < 0.3:
            risk_level = "Nguy cơ thấp"
            risk_class = "success" 
            prediction_text = "An toàn – Tỉ lệ mắc thấp"
        elif proba < 0.6:
            risk_level = "Nguy cơ trung bình"
            risk_class = "warning" 
            prediction_text = "Cần chú ý – Theo dõi sức khỏe"
        else:
            risk_level = "Nguy cơ cao"
            risk_class = "danger" 
            prediction_text = "Cảnh báo – Nên đi kiểm tra y tế chuyên sâu"

        result = {
            "probability": round(proba * 100, 1),
            "level": risk_level,
            "class": risk_class,
            "text": prediction_text
        }
        return render_template("index.html", active_tab="single", single_result=result, old_data=data)
    except Exception as e:
        return render_template("index.html", active_tab="single", error=str(e))

# ================= XỬ LÝ UPLOAD CSV =================
@app.route("/csv", methods=["POST"])
def csv_upload():
    file = request.files.get("file")
    if not file or not file.filename.endswith(".csv"):
        return render_template("index.html", active_tab="csv", error="Vui lòng chọn file .csv hợp lệ")

    filename = file.filename
    path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(path)

    df = pd.read_csv(path)
    
    missing = set(feature_names) - set(df.columns)
    if missing:
        return render_template("index.html", active_tab="csv", error=f"File thiếu cột: {missing}")

    preview_html = df.head(5).to_html(classes="table table-striped table-hover table-sm", index=False, border=0)

    return render_template(
        "index.html", 
        active_tab="csv", 
        csv_preview=preview_html, 
        csv_filename=filename,
        csv_rows=len(df)
    )

# ================= XỬ LÝ DỰ ĐOÁN CSV =================
@app.route("/csv_predict/<filename>")
def csv_predict(filename):
    path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    df = pd.read_csv(path)

    X = df[feature_names]
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)

    df["Probability (%)"] = (proba * 100).round(1)
    df["Prediction"] = ["Có" if x == 1 else "Không" for x in pred]

    yes_count = pred.sum()
    total = len(df)
    yes_rate = round((yes_count / total) * 100, 1)
    no_rate = round(100 - yes_rate, 1)

    result_filename = "result_" + filename
    result_path = os.path.join(app.config["UPLOAD_FOLDER"], result_filename)
    df.to_csv(result_path, index=False)

    result_table = df.head(10).to_html(classes="table table-bordered table-striped", index=False, border=0)

    csv_stats = {
        "total": total,
        "yes_rate": yes_rate,
        "no_rate": no_rate,
        "table": result_table,
        "download_url": url_for('static', filename=f'uploads/{result_filename}')
    }

    return render_template("index.html", active_tab="csv", csv_result=csv_stats)

if __name__ == "__main__":
    app.run(debug=True)