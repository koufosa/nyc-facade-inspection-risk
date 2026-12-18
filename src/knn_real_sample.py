"""Exploratory KNN on a reproducible BUILDING sample of real filings.

This is a provisional experiment until all three NYC datasets are available.
The sample is never presented as a full-population model result.
"""

import os

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

import config
from src import evaluate, prep


def main():
    path = config.PROCESSED_DIR / "filings_only_real.csv"
    df = pd.read_csv(path, dtype={"bin": str, "bbl": str, "cycle": str},
                     parse_dates=["filing_date"])
    bins = np.sort(df["bin"].unique())
    chosen = np.random.default_rng(config.SEED).choice(
        bins, size=min(4000, len(bins)), replace=False)
    df = df[df["bin"].isin(chosen)].copy()
    train, test = prep.split_by_building(df)

    result, fitted = evaluate.run_feature_steps(
        "kNN exploratory real filings", KNeighborsClassifier(),
        {"n_neighbors": [5, 15, 31],
         "weights": ["uniform", "distance"],
         "metric": ["euclidean", "manhattan"]},
        kind="scaled", df=df, save=False, steps=["1_filings_only"])
    search = fitted["1_filings_only"]
    cols = prep.feature_columns(df, "1_filings_only")
    score = search.predict_proba(test[cols])[:, 1]
    top = max(1, int(np.ceil(len(score) * .2)))
    top_idx = np.argsort(score)[-top:]
    capture = test[prep.LABEL].to_numpy()[top_idx].sum() / test[prep.LABEL].sum()

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result["sample_buildings"] = len(chosen)
    result["sample_filings"] = len(df)
    result["train_buildings"] = train.bin.nunique()
    result["test_buildings"] = test.bin.nunique()
    result["top_20pct_unsafe_capture"] = capture
    result.to_csv(config.RESULTS_DIR / "knn_exploratory_real_filings.csv", index=False)
    cv = pd.DataFrame(search.cv_results_)
    cv[["param_model__n_neighbors", "param_model__weights", "param_model__metric",
        "mean_test_score", "std_test_score"]].to_csv(
        config.RESULTS_DIR / "knn_exploratory_cv.csv", index=False)

    # Keep the same distance rule and k to isolate the effect of scaling.
    fixed = {key.removeprefix("model__"): [value]
             for key, value in search.best_params_.items()}
    plain, _ = evaluate.run_feature_steps(
        "kNN unscaled diagnostic", KNeighborsClassifier(),
        fixed,
        kind="plain", df=df, save=False, steps=["1_filings_only"])
    # The fitted search is a pipeline. Its imputer/encoder produces the same
    # columns for the query and training rows before asking for neighbors.
    pipeline = search.best_estimator_
    transformed_train = pipeline.named_steps["prep"].transform(train[cols])
    transformed_test = pipeline.named_steps["prep"].transform(test[cols])
    example_position = int(np.argmax(score))
    _, neighbors = pipeline.named_steps["model"].kneighbors(
        transformed_test[example_position:example_position + 1], n_neighbors=5)
    neighbor_ratings = train.iloc[neighbors[0]]["rating"].tolist()
    diagnostics = [
        f"Scaled held-out ROC AUC: {result.iloc[0].roc_auc:.3f}",
        f"Unscaled held-out ROC AUC (same k, distance, weights): {plain.iloc[0].roc_auc:.3f}",
        f"Top 20% Unsafe capture: {capture:.1%}",
        f"Highest-scored held-out filing: actual {test.iloc[example_position].rating}, "
        f"score {score[example_position]:.3f}; five neighbor ratings: {neighbor_ratings}",
        "All values above are from a 4,000-building exploratory real-data sample.",
    ]
    (config.RESULTS_DIR / "knn_exploratory_diagnostics.txt").write_text(
        "\n".join(diagnostics) + "\n", encoding="utf-8")
    print("\n".join(diagnostics))
    print(f"Sample: {len(df):,} real filings from {len(chosen):,} buildings")
    print(f"Unsafe captured in highest-risk 20%: {capture:.1%}")
    print("Exploratory sample only; full three-dataset results still pending.")


if __name__ == "__main__":
    main()
