"""Diagnostics for the selected full-feature Random Forest on held-out buildings."""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

import config
from src import evaluate, prep


def main():
    df = prep.load_table()
    train, test = prep.split_by_building(df)
    cols = prep.feature_columns(df, "3_plus_violations")
    model = Pipeline([
        ("prep", prep.make_preprocessor(train[cols], "plain")),
        ("model", RandomForestClassifier(n_estimators=100, max_depth=None,
                                          min_samples_leaf=10, class_weight="balanced",
                                          random_state=config.SEED)),
    ])
    model.fit(train[cols], train[prep.LABEL])
    scored = test[["bin", "rating", "f_borough", "f_prior_status", "is_unsafe"]].copy()
    scored["prob_unsafe"] = model.predict_proba(test[cols])[:, 1]
    scored["pred_unsafe"] = (scored["prob_unsafe"] >= 0.5).astype(int)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    scored.to_csv(config.RESULTS_DIR / "rf_heldout_predictions.csv", index=False)

    rows = []
    for feature in ("f_borough", "f_prior_status"):
        for value, part in scored.groupby(feature):
            if len(part) < 50:
                continue
            y = part["is_unsafe"]
            rows.append({"group": feature, "value": value, "n": len(part),
                         "unsafe_rate": y.mean(),
                         "roc_auc": roc_auc_score(y, part["prob_unsafe"])
                         if y.nunique() == 2 else float("nan"),
                         "recall": evaluate.score(y, part["pred_unsafe"],
                                                  part["prob_unsafe"])["recall"]})
    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "rf_subgroups.csv", index=False)
    importance = pd.Series(model.named_steps["model"].feature_importances_,
                           index=model.named_steps["prep"].get_feature_names_out())
    importance.sort_values(ascending=False).head(25).rename("importance").to_csv(
        config.RESULTS_DIR / "rf_feature_importance.csv")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
