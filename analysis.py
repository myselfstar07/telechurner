"""
TeleChurner - analysis charts.

Run after placing the dataset in dataset/:
    python analysis.py

Saves PNG charts to reports/figures/.
"""
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from utils import load_data, clean_data, get_feature_target, get_numeric_categorical_columns
from model import get_models

DATA_PATH = "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv"
FIG_DIR = "reports/figures"

# Palette (validated categorical order) and text inks
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
MODEL_COLORS = {
    "Logistic Regression": BLUE,
    "XGBoost": ORANGE,
    "Random Forest": AQUA,
    "Support Vector Machine": YELLOW,
    "Decision Tree": MAGENTA,
}

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "font.size": 11,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_2,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.titlecolor": TEXT,
    "axes.titlelocation": "left",
    "axes.titlepad": 30,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "legend.frameon": False,
    "legend.labelcolor": TEXT,
})


def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)


def subtitle(ax, text):
    ax.text(0, 1.01, text, transform=ax.transAxes, color=TEXT_2, fontsize=10, va="bottom")


def label_bars_h(ax, bars, values, fmt="{:.0f}%"):
    for bar, v in zip(bars, values):
        ax.text(bar.get_width() + 0.6, bar.get_y() + bar.get_height() / 2,
                fmt.format(v), va="center", color=TEXT, fontsize=10)


# ---------------------------------------------------------------- data charts

def churn_by_tenure(df):
    bins = [-1, 6, 12, 24, 48, 72]
    labels = ["0-6", "7-12", "13-24", "25-48", "49-72"]
    rate = df.groupby(pd.cut(df["tenure"], bins=bins, labels=labels), observed=True)["Churn"].mean() * 100
    counts = df.groupby(pd.cut(df["tenure"], bins=bins, labels=labels), observed=True).size()

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, rate.values, color=BLUE, width=0.6)
    for bar, v, n in zip(bars, rate.values, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1, f"{v:.0f}%",
                ha="center", color=TEXT, fontsize=11, fontweight="bold")
        ax.text(bar.get_x() + bar.get_width() / 2, -6.5, f"n={n:,}",
                ha="center", color=TEXT_2, fontsize=9)
    overall = df["Churn"].mean() * 100
    ax.axhline(overall, color=TEXT_2, linestyle="--", linewidth=1)
    ax.text(4.42, overall + 1, f"overall {overall:.0f}%", color=TEXT_2, fontsize=9, ha="right")
    ax.set_ylim(0, 65)
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.set_xlabel("Tenure (months)", labelpad=18)
    ax.set_ylabel("Churn rate")
    ax.set_title("New customers are the most likely to leave")
    subtitle(ax, "Churn rate by how long the customer has been with the company")
    ax.grid(axis="x", visible=False)
    save(fig, "01_churn_by_tenure.png")


def churn_drivers(df):
    df = df.copy()
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    panels = [("Contract", "Contract"), ("PaymentMethod", "Payment method"),
              ("InternetService", "Internet service"), ("TechSupport", "Tech support"),
              ("OnlineSecurity", "Online security"), ("SeniorCitizen", "Senior citizen")]
    overall = df["Churn"].mean() * 100

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (col, title) in zip(axes.flat, panels):
        rate = (df.groupby(col)["Churn"].mean() * 100).sort_values()
        bars = ax.barh(rate.index, rate.values, color=BLUE, height=0.6)
        label_bars_h(ax, bars, rate.values)
        ax.axvline(overall, color=TEXT_2, linestyle="--", linewidth=1)
        ax.set_xlim(0, 60)
        ax.xaxis.set_major_formatter(PercentFormatter())
        ax.set_title(title, fontsize=12)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle("Which customer groups churn the most", x=0.01, ha="left",
                 fontsize=16, fontweight="bold", color=TEXT)
    fig.text(0.01, 0.925, f"Churn rate per group; dashed line = overall rate ({overall:.0f}%)",
             color=TEXT_2, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    save(fig, "02_churn_drivers.png")


def monthly_charges(df):
    fig, ax = plt.subplots(figsize=(10, 5))
    edges = np.arange(15, 125, 5)
    for value, name, color in [(0, "Stayed", BLUE), (1, "Churned", ORANGE)]:
        data = df.loc[df["Churn"] == value, "MonthlyCharges"]
        hist, _ = np.histogram(data, bins=edges)
        share = hist / hist.sum() * 100
        ax.step(edges[:-1], share, where="post", color=color, linewidth=2, label=name)
        ax.axvline(data.median(), color=color, linestyle=":", linewidth=1.5)
        ax.text(data.median() + 1, 15.2, f"median ${data.median():.0f}", color=TEXT, fontsize=9)
    ax.set_ylim(0, 16.5)
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_xlabel("Monthly charges ($)")
    ax.set_ylabel("Share of group")
    ax.set_title("Customers who left were paying more each month")
    subtitle(ax, "Distribution of monthly charges, churned vs. stayed (each group sums to 100%)")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.92))
    save(fig, "03_monthly_charges.png")


def tenure_contract_heatmap(df):
    bins = [-1, 6, 12, 24, 48, 72]
    labels = ["0-6", "7-12", "13-24", "25-48", "49-72"]
    t = df.assign(TenureBand=pd.cut(df["tenure"], bins=bins, labels=labels))
    rate = t.pivot_table(index="Contract", columns="TenureBand", values="Churn",
                         aggfunc="mean", observed=True) * 100
    rate = rate.loc[["Month-to-month", "One year", "Two year"]]

    fig, ax = plt.subplots(figsize=(10, 4.2))
    im = ax.imshow(rate.values, cmap="Blues", vmin=0, vmax=60, aspect="auto")
    for i in range(rate.shape[0]):
        for j in range(rate.shape[1]):
            v = rate.values[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=11,
                    color="white" if v > 35 else TEXT)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(3), rate.index)
    ax.set_xlabel("Tenure (months)")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, format=PercentFormatter())
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(colors=TEXT_2, length=0)
    ax.set_title("Month-to-month customers in their first year are the riskiest")
    subtitle(ax, "Churn rate by contract type and tenure")
    save(fig, "04_tenure_contract_heatmap.png")


def addon_services(df):
    services = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                "TechSupport", "StreamingTV", "StreamingMovies"]
    internet = df[df["InternetService"] != "No"].copy()
    internet["Addons"] = (internet[services] == "Yes").sum(axis=1)
    rate = internet.groupby("Addons")["Churn"].mean() * 100
    counts = internet.groupby("Addons").size()

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(rate.index, rate.values, color=BLUE, linewidth=2, marker="o", markersize=8)
    for x, v, n in zip(rate.index, rate.values, counts.values):
        ax.text(x, v + 2.2, f"{v:.0f}%", ha="center", color=TEXT, fontsize=10, fontweight="bold")
        ax.text(x, -7.5, f"n={n:,}", ha="center", color=TEXT_2, fontsize=9)
    ax.set_ylim(0, 60)
    ax.set_xticks(rate.index)
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.set_xlabel("Number of add-on services (security, backup, protection, support, streaming)", labelpad=18)
    ax.set_ylabel("Churn rate")
    ax.set_title("Each extra add-on service lowers churn")
    subtitle(ax, "Internet customers only")
    save(fig, "05_addon_services.png")


# --------------------------------------------------------------- model charts

def train_all(df):
    X, y = get_feature_target(df)
    num, cat = get_numeric_categorical_columns(X)
    pre = ColumnTransformer([("num", StandardScaler(), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    fitted = {}
    for name, model in get_models().items():
        pipe = Pipeline([("preprocessor", pre), ("model", model)]).fit(X_train, y_train)
        fitted[name] = pipe
    return fitted, X_test, y_test


def roc_curves(fitted, X_test, y_test):
    fig, ax = plt.subplots(figsize=(7.5, 7))
    order = sorted(fitted, key=lambda n: -roc_auc_score(y_test, fitted[n].predict_proba(X_test)[:, 1]))
    for name in order:
        prob = fitted[name].predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc = roc_auc_score(y_test, prob)
        ax.plot(fpr, tpr, color=MODEL_COLORS[name], linewidth=2, label=f"{name}  (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], color=TEXT_2, linestyle="--", linewidth=1)
    ax.text(0.62, 0.56, "random guess", color=TEXT_2, fontsize=9, rotation=40)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("False positive rate (loyal customers wrongly flagged)")
    ax.set_ylabel("True positive rate (churners caught)")
    ax.set_title("ROC curves: four models are close, the decision tree lags")
    ax.legend(loc="lower right")
    save(fig, "06_roc_curves.png")


def metric_comparison(fitted, X_test, y_test):
    from sklearn.metrics import precision_score, recall_score
    rows = []
    for name, pipe in fitted.items():
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        rows.append((name, recall_score(y_test, pred), precision_score(y_test, pred),
                     roc_auc_score(y_test, prob)))
    res = pd.DataFrame(rows, columns=["Model", "Recall", "Precision", "ROC-AUC"]).sort_values("Recall")

    fig, ax = plt.subplots(figsize=(11, 5.5))
    y = np.arange(len(res))
    h = 0.26
    for k, (metric, color) in enumerate([("Recall", BLUE), ("Precision", ORANGE), ("ROC-AUC", AQUA)]):
        bars = ax.barh(y + (1 - k) * h, res[metric] * 100, height=h - 0.03, color=color, label=metric)
        for bar, v in zip(bars, res[metric] * 100):
            ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2, f"{v:.0f}",
                    va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, res["Model"])
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(PercentFormatter())
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    ax.set_title("Recall vs. precision trade-off across models")
    subtitle(ax, "Recall = share of churners caught; precision = share of flagged customers who really churn")
    save(fig, "07_model_metrics.png")


def logreg_coefficients(fitted):
    pipe = fitted["Logistic Regression"]
    names = pipe.named_steps["preprocessor"].get_feature_names_out()
    names = [n.replace("num__", "").replace("cat__", "").replace("_", " = ", 1) for n in names]
    coef = pd.Series(pipe.named_steps["model"].coef_[0], index=names)
    # "No internet service" dummies repeat InternetService = No, so drop them
    coef = coef[~coef.index.str.contains("No internet service")]
    top = coef.reindex(coef.abs().sort_values(ascending=False).index[:14]).sort_values()

    fig, ax = plt.subplots(figsize=(10, 6.5))
    colors = [ORANGE if v > 0 else BLUE for v in top.values]
    ax.barh(top.index, top.values, color=colors, height=0.6)
    ax.axvline(0, color=TEXT_2, linewidth=1)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Logistic regression coefficient (log-odds)")
    lim = max(abs(top.values)) * 1.15
    ax.set_xlim(-lim, lim)
    ax.text(lim * 0.97, -0.9, "raises churn risk  →", color=ORANGE, ha="right", fontsize=10, fontweight="bold")
    ax.text(-lim * 0.97, -0.9, "←  lowers churn risk", color=BLUE, ha="left", fontsize=10, fontweight="bold")
    ax.set_ylim(-1.4, len(top) - 0.4)
    ax.set_title("What pushes churn up or down (Logistic Regression)")
    subtitle(ax, "Top 14 features by coefficient size; numeric features are standardised")
    save(fig, "08_churn_factors_direction.png")


def gains_chart(fitted, X_test, y_test):
    prob = fitted["Logistic Regression"].predict_proba(X_test)[:, 1]
    order = np.argsort(-prob)
    caught = np.cumsum(y_test.values[order]) / y_test.sum() * 100
    contacted = np.arange(1, len(prob) + 1) / len(prob) * 100

    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.plot(contacted, caught, color=BLUE, linewidth=2, label="Target by model risk score")
    ax.plot([0, 100], [0, 100], color=TEXT_2, linestyle="--", linewidth=1, label="Target at random")
    i = int(len(prob) * 0.3) - 1
    ax.plot(contacted[i], caught[i], "o", color=BLUE, markersize=9,
            markeredgecolor="white", markeredgewidth=2)
    ax.annotate(f"Contact the riskiest 30%\n→ reach {caught[i]:.0f}% of all churners",
                xy=(contacted[i], caught[i]), xytext=(38, 52), color=TEXT, fontsize=10,
                arrowprops=dict(arrowstyle="-", color=TEXT_2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 101)
    ax.xaxis.set_major_formatter(PercentFormatter())
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.set_xlabel("Share of customers contacted (highest risk first)")
    ax.set_ylabel("Share of churners reached")
    ax.set_title("Using the model to target retention offers")
    subtitle(ax, "Cumulative gains on the test set (Logistic Regression)")
    ax.legend(loc="lower right")
    save(fig, "09_cumulative_gains.png")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    df = clean_data(load_data(DATA_PATH))

    churn_by_tenure(df)
    churn_drivers(df)
    monthly_charges(df)
    tenure_contract_heatmap(df)
    addon_services(df)

    fitted, X_test, y_test = train_all(df)
    roc_curves(fitted, X_test, y_test)
    metric_comparison(fitted, X_test, y_test)
    logreg_coefficients(fitted)
    gains_chart(fitted, X_test, y_test)


if __name__ == "__main__":
    main()
