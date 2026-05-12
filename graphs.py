"""
graphs.py - Dynamic Visualization Generator
Student Feedback Sentiment Analysis System
"""

import os
import sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from datetime import datetime

GRAPH_DIR = os.path.join("static", "graphs")
os.makedirs(GRAPH_DIR, exist_ok=True)

# ─── Color Palette ────────────────────────────────────────────────────────────
COLORS = {
    "Good":    "#4ade80",  # green
    "Neutral": "#facc15",  # yellow
    "Bad":     "#f87171",  # red
    "bg":      "#0f172a",
    "card":    "#1e293b",
    "text":    "#e2e8f0",
    "grid":    "#334155",
}

def _apply_dark_style():
    plt.rcParams.update({
        "figure.facecolor":  COLORS["bg"],
        "axes.facecolor":    COLORS["card"],
        "axes.edgecolor":    COLORS["grid"],
        "axes.labelcolor":   COLORS["text"],
        "xtick.color":       COLORS["text"],
        "ytick.color":       COLORS["text"],
        "text.color":        COLORS["text"],
        "grid.color":        COLORS["grid"],
        "grid.alpha":        0.4,
        "font.family":       "DejaVu Sans",
        "font.size":         11,
    })


def load_db_data():
    db_path = "database.db"
    if not os.path.exists(db_path):
        return pd.DataFrame(columns=["id", "text", "sentiment", "timestamp"])
    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql("SELECT * FROM feedback_data ORDER BY timestamp", conn)
    except Exception:
        df = pd.DataFrame(columns=["id", "text", "sentiment", "timestamp"])
    conn.close()
    return df


def generate_bar_chart(df: pd.DataFrame):
    """Sentiment distribution bar chart."""
    _apply_dark_style()
    fig, ax = plt.subplots(figsize=(7, 4.5))

    counts = df["sentiment"].value_counts().reindex(["Good", "Neutral", "Bad"], fill_value=0)
    bars = ax.bar(counts.index, counts.values,
                  color=[COLORS[l] for l in counts.index],
                  width=0.5, edgecolor="none", zorder=3)

    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                str(val), ha="center", va="bottom", fontweight="bold",
                color=COLORS["text"], fontsize=13)

    ax.set_xlabel("Sentiment", fontsize=12, labelpad=8)
    ax.set_ylabel("Count", fontsize=12, labelpad=8)
    ax.set_title("Sentiment Distribution", fontsize=15, fontweight="bold",
                 color=COLORS["text"], pad=14)
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    path = os.path.join(GRAPH_DIR, "bar_chart.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    return path


def generate_pie_chart(df: pd.DataFrame):
    """Pie chart showing Good / Neutral / Bad proportions."""
    _apply_dark_style()
    fig, ax = plt.subplots(figsize=(6, 5))

    counts = df["sentiment"].value_counts().reindex(["Good", "Neutral", "Bad"], fill_value=0)
    non_zero = counts[counts > 0]

    if non_zero.empty:
        ax.text(0.5, 0.5, "No data yet", ha="center", va="center",
                transform=ax.transAxes, color=COLORS["text"], fontsize=14)
        ax.axis("off")
    else:
        wedges, texts, autotexts = ax.pie(
            non_zero.values,
            labels=non_zero.index,
            colors=[COLORS[l] for l in non_zero.index],
            autopct="%1.1f%%",
            startangle=140,
            pctdistance=0.75,
            wedgeprops=dict(edgecolor=COLORS["bg"], linewidth=2),
        )
        for t in texts:
            t.set_color(COLORS["text"])
            t.set_fontsize(12)
        for at in autotexts:
            at.set_color(COLORS["bg"])
            at.set_fontweight("bold")
            at.set_fontsize(11)

    ax.set_title("Sentiment Breakdown", fontsize=15, fontweight="bold",
                 color=COLORS["text"], pad=14)
    plt.tight_layout()
    path = os.path.join(GRAPH_DIR, "pie_chart.png")
    plt.savefig(path, dpi=120, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()
    return path


def generate_trend_chart(df: pd.DataFrame):
    """Time-based sentiment trend (rolling counts)."""
    _apply_dark_style()
    fig, ax = plt.subplots(figsize=(9, 4.5))

    if df.empty or "timestamp" not in df.columns:
        ax.text(0.5, 0.5, "No data yet", ha="center", va="center",
                transform=ax.transAxes, color=COLORS["text"], fontsize=14)
        ax.axis("off")
    else:
        try:
            df = df.copy()
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df = df.sort_values("timestamp")
            df.set_index("timestamp", inplace=True)

            for label in ["Good", "Neutral", "Bad"]:
                subset = df[df["sentiment"] == label].resample("1min").size().rolling(3, min_periods=1).mean()
                if subset.sum() > 0:
                    ax.plot(subset.index, subset.values, label=label,
                            color=COLORS[label], linewidth=2.5, marker="o",
                            markersize=5)

            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
            ax.legend(loc="upper left", framealpha=0.3, labelcolor=COLORS["text"])
        except Exception as e:
            ax.text(0.5, 0.5, f"Chart error: {e}", ha="center", va="center",
                    transform=ax.transAxes, color=COLORS["text"])

    ax.set_title("Sentiment Trend Over Time", fontsize=15, fontweight="bold",
                 color=COLORS["text"], pad=14)
    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Avg Count (rolling)", fontsize=11)
    ax.yaxis.grid(True)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    path = os.path.join(GRAPH_DIR, "trend_chart.png")
    plt.savefig(path, dpi=120, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()
    return path


def generate_confusion_matrix(cm: list, labels=None):
    """Render a confusion matrix heatmap."""
    _apply_dark_style()
    labels = labels or ["Good", "Neutral", "Bad"]
    import numpy as np
    cm_arr = np.array(cm)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(cm_arr, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax,
                linewidths=0.5, cbar=True,
                annot_kws={"size": 14, "weight": "bold"})

    ax.set_xlabel("Predicted", fontsize=12, labelpad=8)
    ax.set_ylabel("Actual",    fontsize=12, labelpad=8)
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold",
                 color=COLORS["text"], pad=12)

    plt.tight_layout()
    path = os.path.join(GRAPH_DIR, "confusion_matrix.png")
    plt.savefig(path, dpi=120, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()
    return path


def generate_all():
    """Generate all charts from current DB and return their paths."""
    df = load_db_data()
    paths = {
        "bar":   generate_bar_chart(df),
        "pie":   generate_pie_chart(df),
        "trend": generate_trend_chart(df),
    }
    return paths
