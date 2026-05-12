"""
app.py - Flask Application
Student Feedback Sentiment Analysis System

Run:  python app.py
"""

import os, io, csv, json, pickle, time
import pandas as pd
from flask import (Flask, render_template, request, jsonify,
                   send_file, redirect, url_for)

from database import init_db, insert_feedback, update_sentiment, get_all_feedback, get_feedback_count
from train_model import train, predict
from graphs import generate_all, generate_confusion_matrix

# ─── Config ──────────────────────────────────────────────────────────────────
RETRAIN_EVERY    = 10          # auto-retrain after this many new inputs
UPLOAD_FOLDER    = "uploads"
ALLOWED_EXT      = {"csv", "xlsx", "xls"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(os.path.join("static", "graphs"), exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB

# Globals
last_train_count = 0
train_metrics    = {}

EMOJI_MAP = {"Good": "😊", "Neutral": "😐", "Bad": "😡"}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def maybe_retrain():
    """Retrain if enough new samples have been added since last train."""
    global last_train_count, train_metrics
    current = get_feedback_count()
    if current - last_train_count >= RETRAIN_EVERY:
        metrics = train(verbose=True)
        if metrics:
            train_metrics    = metrics
            last_train_count = current
            generate_all()
            # Regenerate confusion matrix if available
            try:
                cm = metrics["naive_bayes"]["confusion_matrix"]
                generate_confusion_matrix(cm)
            except Exception:
                pass
        return True
    return False


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    generate_all()
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_route():
    data = request.get_json(force=True)
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "Empty input"}), 400

    sentiment, confidence, polarity, top_words = predict(text)
    insert_feedback(text, sentiment)
    maybe_retrain()
    generate_all()

    return jsonify({
        "sentiment":   sentiment,
        "confidence":  confidence,
        "polarity":    round(polarity, 3),
        "emoji":       EMOJI_MAP.get(sentiment, "🤔"),
        "top_words":   top_words,
        "timestamp":   time.strftime("%Y-%m-%d %H:%M:%S"),
    })


@app.route("/correct", methods=["POST"])
def correct_route():
    data     = request.get_json(force=True)
    rec_id   = data.get("id")
    new_sent = data.get("sentiment", "").strip().capitalize()
    if not rec_id or new_sent not in ("Good", "Neutral", "Bad"):
        return jsonify({"error": "Invalid correction"}), 400
    update_sentiment(rec_id, new_sent)
    return jsonify({"success": True})


@app.route("/retrain", methods=["POST"])
def retrain_route():
    global last_train_count, train_metrics
    metrics = train(verbose=True)
    if not metrics:
        return jsonify({"error": "Not enough data to retrain"}), 400
    train_metrics    = metrics
    last_train_count = get_feedback_count()
    generate_all()
    try:
        cm = metrics["naive_bayes"]["confusion_matrix"]
        generate_confusion_matrix(cm)
    except Exception:
        pass
    return jsonify({"success": True, "metrics": {
        "samples":   metrics["samples"],
        "model":     metrics["model_name"],
        "accuracy":  metrics["naive_bayes"]["accuracy"],
        "f1":        metrics["naive_bayes"]["f1"],
        "cv_mean":   metrics["cv_mean"],
        "cv_std":    metrics["cv_std"],
        "regression": metrics["naive_bayes"]["regression"],
    }})


@app.route("/history")
def history_route():
    records = get_all_feedback()
    return jsonify(records)


@app.route("/upload", methods=["POST"])
def upload_route():
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400
    f = request.files["file"]
    if not f or not allowed_file(f.filename):
        return jsonify({"error": "Invalid file type"}), 400

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], f.filename)
    f.save(filepath)

    try:
        if f.filename.endswith(".csv"):
            df = pd.read_csv(filepath)
        else:
            df = pd.read_excel(filepath)
    except Exception as e:
        return jsonify({"error": f"Could not read file: {e}"}), 400

    # Find text column
    text_col = next((c for c in df.columns
                     if "text" in c.lower() or "feedback" in c.lower()), None)
    if not text_col:
        text_col = df.columns[0]

    results = []
    for _, row in df.iterrows():
        text = str(row.get(text_col, "")).strip()
        if not text:
            continue
        try:
            sentiment, confidence, polarity, top_words = predict(text)
            insert_feedback(text, sentiment)
            results.append({
                "text":       text,
                "sentiment":  sentiment,
                "confidence": confidence,
                "polarity":   round(polarity, 3),
                "emoji":      EMOJI_MAP.get(sentiment, "🤔"),
            })
        except Exception:
            pass

    generate_all()
    return jsonify({"count": len(results), "results": results})


@app.route("/download")
def download_route():
    records = get_all_feedback()
    if not records:
        return jsonify({"error": "No data to export"}), 400

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=["id", "text", "sentiment",
                                                 "corrected", "timestamp"])
    writer.writeheader()
    writer.writerows(records)
    output.seek(0)

    return send_file(
        io.BytesIO(output.getvalue().encode()),
        mimetype="text/csv",
        as_attachment=True,
        download_name="sentiment_results.csv",
    )


@app.route("/metrics")
def metrics_route():
    return jsonify(train_metrics)


@app.route("/graphs")
def graphs_route():
    """Return timestamps so frontend knows to refresh images."""
    t = int(time.time())
    return jsonify({
        "bar":     f"/static/graphs/bar_chart.png?v={t}",
        "pie":     f"/static/graphs/pie_chart.png?v={t}",
        "trend":   f"/static/graphs/trend_chart.png?v={t}",
        "cm":      f"/static/graphs/confusion_matrix.png?v={t}",
    })


# ─── Bootstrap ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n🚀  Starting Student Feedback Sentiment Analysis System…")
    init_db()

    # Initial model train if not present
    if not os.path.exists(os.path.join("model", "model.pkl")):
        print("   ⚙️  Training initial model…")
        metrics = train(verbose=True)
        if metrics:
            train_metrics    = metrics
            last_train_count = get_feedback_count()
    else:
        print("   ✅  Pre-trained model found.")

    # Generate initial graphs
    generate_all()
    print("   📊  Graphs generated.")
    print("   🌐  Open http://127.0.0.1:5000  in your browser.\n")

    app.run(debug=True, host="0.0.0.0", port=5000)
