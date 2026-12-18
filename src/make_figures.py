"""Save reproducible figures from the real-data comparison and diagnostics."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_curve

import config
from src import prep


def main():
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = prep.load_table()
    table = pd.read_csv(config.COMPARISON_PATH)
    pred = pd.read_csv(config.RESULTS_DIR / "rf_heldout_predictions.csv")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    df.rating.value_counts().reindex(["SAFE", "SWARMP", "UNSAFE"]).plot.bar(
        ax=ax, color=["#467a70", "#d99f40", "#c45b5b"])
    ax.set(ylabel="Initial filings", title="Real NYC facade ratings (n=53,498)")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "rating_counts.png", dpi=170)
    plt.close(fig)

    view = table[table.step != "0_baseline"].pivot(
        index="model", columns="step", values="roc_auc")
    view = view[["1_filings_only", "2_plus_pluto", "3_plus_violations"]]
    ax = view.plot.bar(figsize=(10, 4.5), ylim=(0.6, 0.85), width=.78,
                       color=["#597e91", "#d8a448", "#b65658"])
    ax.set(ylabel="Held-out ROC AUC", xlabel="", title="Models on the same unseen buildings")
    ax.legend(["Filings", "+ PLUTO", "+ prior violations"], loc="lower right")
    ax.tick_params(axis="x", rotation=30)
    ax.figure.tight_layout()
    ax.figure.savefig(config.RESULTS_DIR / "model_comparison.png", dpi=170)
    plt.close(ax.figure)

    cm = confusion_matrix(pred.is_unsafe, pred.pred_unsafe, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ConfusionMatrixDisplay(cm, display_labels=["Not Unsafe", "Unsafe"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title("Random Forest on held-out buildings")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "rf_confusion_matrix.png", dpi=170)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(pred.is_unsafe, pred.prob_unsafe)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color="#a94a55", label="Random Forest (AUC 0.806)")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Held-out ROC curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "rf_roc.png", dpi=170)
    plt.close(fig)
    print("Saved four figures in results/")


if __name__ == "__main__":
    main()
