"""Run all real-data model comparisons without a Jupyter kernel."""
import argparse

from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

import config
from src import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*", default=[])
    args = parser.parse_args()
    models = args.models or ["baselines", "nb", "knn", "cart", "rf", "mlp"]
    for name in models:
        print(f"Running {name}", flush=True)
        if name == "baselines":
            print(evaluate.run_baselines().to_string(index=False), flush=True)
        elif name == "nb":
            evaluate.run_feature_steps("Naive Bayes", BernoulliNB(),
                                       {"alpha": [0.1, 0.5, 1.0, 2.0]}, kind="binned")
        elif name == "knn":
            for weight in ("uniform", "distance"):
                evaluate.run_feature_steps(
                    "kNN (distance-weighted)" if weight == "distance" else "kNN (uniform)",
                    KNeighborsClassifier(weights=weight),
                    {"n_neighbors": [15, 51]}, kind="scaled")
        elif name == "cart":
            evaluate.run_feature_steps(
                "CART", DecisionTreeClassifier(random_state=config.SEED),
                {"max_depth": [4, 8], "min_samples_leaf": [20, 75],
                 "class_weight": [None, "balanced"]}, kind="plain")
        elif name == "rf":
            evaluate.run_feature_steps(
                "Random Forest", RandomForestClassifier(n_estimators=100,
                                                         random_state=config.SEED),
                {"max_depth": [8, None], "min_samples_leaf": [10, 30],
                 "class_weight": [None, "balanced"]}, kind="plain")
        elif name == "mlp":
            evaluate.run_feature_steps(
                "Neural network", MLPClassifier(early_stopping=True, max_iter=300,
                                                random_state=config.SEED),
                {"hidden_layer_sizes": [(32,), (64, 32)], "alpha": [1e-4, 1e-2]},
                kind="scaled")
        else:
            raise ValueError(f"Unknown model {name}")


if __name__ == "__main__":
    main()
