"""
train_model.py - Model Training & Evaluation
Student Feedback Sentiment Analysis System

Usage:
    python train_model.py
"""

import os, pickle, sqlite3, warnings
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                              confusion_matrix, classification_report, r2_score,
                              mean_squared_error)
from preprocessing import preprocess

warnings.filterwarnings("ignore")

MODEL_DIR  = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
VEC_PATH   = os.path.join(MODEL_DIR, "vectorizer.pkl")
DATA_PATH  = "sample_dataset.xlsx"
DB_PATH    = "database.db"

LABEL_MAP  = {"Good": 1, "Neutral": 0, "Bad": -1}
os.makedirs(MODEL_DIR, exist_ok=True)


# ─── Data Loading ─────────────────────────────────────────────────────────────

def load_excel_data():
    """Load base dataset from Excel."""
    if not os.path.exists(DATA_PATH):
        print(f"[WARN] {DATA_PATH} not found — skipping Excel data.")
        return pd.DataFrame(columns=["feedback_text", "sentiment"])
    df = pd.read_excel(DATA_PATH)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    df = df[["feedback_text", "sentiment"]].dropna()
    df["sentiment"] = df["sentiment"].str.strip().str.capitalize()
    return df


def load_db_data():
    """Load feedback data from SQLite database."""
    if not os.path.exists(DB_PATH):
        return pd.DataFrame(columns=["feedback_text", "sentiment"])
    conn = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql("SELECT text AS feedback_text, sentiment FROM feedback_data", conn)
    except Exception:
        df = pd.DataFrame(columns=["feedback_text", "sentiment"])
    conn.close()
    return df


def build_dataset():
    """Combine Excel and DB data, apply preprocessing."""
    df = pd.concat([load_excel_data(), load_db_data()], ignore_index=True)
    df["sentiment"] = df["sentiment"].str.strip().str.capitalize()
    df = df[df["sentiment"].isin(["Good", "Neutral", "Bad"])].drop_duplicates(subset="feedback_text")

    processed, polarities, pos_emojis, neg_emojis = [], [], [], []
    for text in df["feedback_text"]:
        p_text, pol, pos_e, neg_e = preprocess(str(text))
        processed.append(p_text)
        polarities.append(pol)
        pos_emojis.append(pos_e)
        neg_emojis.append(neg_e)

    df["processed"]  = processed
    df["polarity"]   = polarities
    df["pos_emojis"] = pos_emojis
    df["neg_emojis"] = neg_emojis
    df = df[df["processed"].str.strip() != ""]
    return df


# ─── Feature Engineering ──────────────────────────────────────────────────────

def build_features(df: pd.DataFrame, vectorizer=None, fit: bool = True):
    """TF-IDF + extra numeric features → combined feature matrix."""
    from scipy.sparse import hstack, csr_matrix

    if fit:
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=5000,
            sublinear_tf=True,
            min_df=1
        )
        tfidf = vectorizer.fit_transform(df["processed"])
    else:
        tfidf = vectorizer.transform(df["processed"])

    extras = csr_matrix(df[["polarity", "pos_emojis", "neg_emojis"]].values.astype(float))
    X = hstack([tfidf, extras])
    return X, vectorizer


# ─── Metrics ──────────────────────────────────────────────────────────────────

def regression_metrics(y_true_labels, y_pred_labels):
    """Convert labels to numeric and compute R², MSE, RMSE."""
    y_true_num = np.array([LABEL_MAP.get(l, 0) for l in y_true_labels])
    y_pred_num = np.array([LABEL_MAP.get(l, 0) for l in y_pred_labels])
    r2   = r2_score(y_true_num, y_pred_num)
    mse  = mean_squared_error(y_true_num, y_pred_num)
    rmse = np.sqrt(mse)
    return {"r2": round(r2, 4), "mse": round(mse, 4), "rmse": round(rmse, 4)}


def evaluate_model(model, X_test, y_test):
    """Full evaluation metrics for a trained model."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=["Good", "Neutral", "Bad"])
    reg = regression_metrics(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    return {
        "accuracy":  round(acc, 4),
        "precision": round(p, 4),
        "recall":    round(r, 4),
        "f1":        round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "regression": reg,
        "report": report,
    }


# ─── Training Pipeline ────────────────────────────────────────────────────────

def train(verbose: bool = True):
    """Main training pipeline. Returns metrics dict."""
    df = build_dataset()
    if len(df) < 6:
        print(f"[WARN] Only {len(df)} samples — need at least 6 to train.")
        return None

    X, vectorizer = build_features(df, fit=True)
    y = df["sentiment"].values

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── Naive Bayes (primary model) ──
    # NB requires non-negative; shift extra features to [0,1] range
    from sklearn.preprocessing import MinMaxScaler
    from scipy.sparse import hstack, csr_matrix
    import numpy as np

    # Extract and scale only the extra numeric features (polarity, emoji counts)
    # TF-IDF is already non-negative; polarity can be negative
    tfidf_train = X_train[:, :-3]
    tfidf_test  = X_test[:, :-3]
    extra_train = X_train[:, -3:].toarray()
    extra_test  = X_test[:, -3:].toarray()

    scaler = MinMaxScaler()
    extra_train_scaled = scaler.fit_transform(extra_train)
    extra_test_scaled  = scaler.transform(extra_test)

    X_train_nb = hstack([tfidf_train, csr_matrix(extra_train_scaled)])
    X_test_nb  = hstack([tfidf_test,  csr_matrix(extra_test_scaled)])

    nb_model = MultinomialNB(alpha=0.5)
    nb_model.fit(X_train_nb, y_train)
    nb_metrics = evaluate_model(nb_model, X_test_nb, y_test)

    # ── Logistic Regression (comparison) ──
    lr_model = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=42)
    lr_model.fit(X_train, y_train)
    lr_metrics = evaluate_model(lr_model, X_test, y_test)

    # ── Cross-validation (5-fold) ──
    cv = StratifiedKFold(n_splits=min(5, len(df) // 3), shuffle=True, random_state=42)
    cv_scores = cross_val_score(lr_model, X, y, cv=cv, scoring="f1_weighted")

    # ── Choose best model ──
    if nb_metrics["f1"] >= lr_metrics["f1"]:
        best_model = (nb_model, "NaiveBayes", scaler)
    else:
        best_model = (lr_model, "LogisticRegression", None)

    model_obj, model_name, scaler_obj = best_model

    # Save artefacts
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": model_obj, "scaler": scaler_obj, "name": model_name}, f)
    with open(VEC_PATH, "wb") as f:
        pickle.dump(vectorizer, f)

    metrics = {
        "samples": len(df),
        "model_name": model_name,
        "naive_bayes": nb_metrics,
        "logistic_regression": lr_metrics,
        "cv_scores": cv_scores.tolist(),
        "cv_mean": round(cv_scores.mean(), 4),
        "cv_std":  round(cv_scores.std(), 4),
    }

    if verbose:
        print(f"\n{'='*50}")
        print(f"  MODEL TRAINING COMPLETE")
        print(f"{'='*50}")
        print(f"  Samples       : {len(df)}")
        print(f"  Best Model    : {model_name}")
        print(f"  NB  Accuracy  : {nb_metrics['accuracy']:.4f}  F1: {nb_metrics['f1']:.4f}")
        print(f"  LR  Accuracy  : {lr_metrics['accuracy']:.4f}  F1: {lr_metrics['f1']:.4f}")
        print(f"  CV  F1 Mean   : {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")
        print(f"{'='*50}\n")

    return metrics


# ─── Prediction ───────────────────────────────────────────────────────────────

def predict(text: str):
    """Predict sentiment for a single text. Returns (sentiment, confidence, polarity, top_words)."""
    from scipy.sparse import hstack, csr_matrix
    import numpy as np

    if not os.path.exists(MODEL_PATH) or not os.path.exists(VEC_PATH):
        train(verbose=False)

    with open(MODEL_PATH, "rb") as f:
        artefact = pickle.load(f)
    with open(VEC_PATH, "rb") as f:
        vectorizer = pickle.load(f)

    model  = artefact["model"]
    scaler = artefact.get("scaler")

    p_text, polarity, pos_e, neg_e = preprocess(text)
    if not p_text.strip():
        p_text = text.lower()

    tfidf  = vectorizer.transform([p_text])
    extras = np.array([[polarity, pos_e, neg_e]])

    if scaler is not None:
        # NaiveBayes path: scale only extras then combine
        extras_scaled = scaler.transform(extras)
        X = hstack([tfidf, csr_matrix(extras_scaled)])
    else:
        # LogisticRegression path: raw extras
        X = hstack([tfidf, csr_matrix(extras)])

    sentiment  = model.predict(X)[0]
    proba      = model.predict_proba(X)[0]
    confidence = round(float(max(proba)) * 100, 1)

    # Top influential words
    feature_names = vectorizer.get_feature_names_out()
    tfidf_array   = vectorizer.transform([p_text]).toarray()[0]
    top_idx       = tfidf_array.argsort()[::-1][:5]
    top_words     = [feature_names[i] for i in top_idx if tfidf_array[i] > 0]

    return sentiment, confidence, polarity, top_words


if __name__ == "__main__":
    metrics = train()
    if metrics:
        test_texts = [
            "This course was absolutely wonderful!",
            "It was okay, nothing special",
            "Terrible experience, waste of time",
        ]
        print("Sample Predictions:")
        for t in test_texts:
            s, c, p, w = predict(t)
            print(f"  [{s:8s} {c:.1f}%] polarity={p:.2f}  words={w}  → '{t}'")
