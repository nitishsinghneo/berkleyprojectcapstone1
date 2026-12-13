"""Tune flaky-test rankings on training projects and score each unseen project."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut

from evaluate import (
    NUMERIC, RANKING_NAMES, ROOT, RUNTIME, build_models, evaluate_budgets,
    load_dataset, paired_comparison, rank_tests, summarize,
)

BUDGET = 50
INNER_SPLITS = 3
TEXT_MODEL = "Logistic regression + test names"
GRIDS = {
    "Logistic regression": {"logisticregression__C": [0.01, 0.1, 1, 10]},
    "Decision tree": {
        "decisiontreeclassifier__max_depth": [3, 5, 8],
        "decisiontreeclassifier__min_samples_leaf": [15, 40],
    },
    "Random forest": {
        "randomforestclassifier__max_depth": [6, 12],
        "randomforestclassifier__min_samples_leaf": [3, 15],
    },
    TEXT_MODEL: {"logisticregression__C": [0.01, 0.1, 1, 10]},
}


def first_50_found(model, features, outcomes):
    """Total known flakes in each validation project's first 50 reviews."""
    review = features[["project", "test_name"]].assign(
        score=model.predict_proba(features)[:, 1], flaky=np.asarray(outcomes)
    )
    review = review.sort_values(["score", "test_name"], ascending=[False, True])
    return int(review.groupby("project", sort=False).head(BUDGET)["flaky"].sum())


def score_projects(data):
    features = data[["project", "test_name", "testMethodName", *NUMERIC]].copy()
    features["testMethodName"] = features["testMethodName"].fillna("")
    target, groups = data["flaky"], data["project"]
    scores, choices, importances = [], [], []
    for train, test in LeaveOneGroupOut().split(features, target, groups):
        train_features, test_features = features.iloc[train], features.iloc[test]
        train_target, test_target = target.iloc[train], target.iloc[test]
        project = groups.iloc[test[0]]
        assert project not in set(groups.iloc[train])
        held_out = data.iloc[test][["project", "test_name", "ExecutionTime", "flaky"]].copy()
        print(f"Tuning on other projects and testing on {project}", flush=True)

        for name, model in build_models().items():
            search = GridSearchCV(
                model, GRIDS[name], scoring=first_50_found, cv=GroupKFold(INNER_SPLITS),
                n_jobs=1, error_score="raise",
            )
            search.fit(train_features, train_target, groups=groups.iloc[train])
            held_out[name] = search.predict_proba(test_features)[:, 1]
            choices.append({
                "project": project, "strategy": name, "candidates": len(search.cv_results_["params"]),
                "selected_parameters": json.dumps(search.best_params_, sort_keys=True),
                "mean_inner_fold_found": search.best_score_,
            })
            if name == "Logistic regression" and test_target.any():
                # Keep project and test IDs fixed and shuffle one model input at a time.
                importance = permutation_importance(
                    search.best_estimator_, test_features[NUMERIC], test_target,
                    scoring="average_precision", n_repeats=5, random_state=42,
                )
                importances.extend(
                    {"project": project, "feature": feature, "average_precision_drop": drop}
                    for feature, drop in zip(NUMERIC, importance.importances_mean, strict=True)
                )
        held_out[RUNTIME] = held_out["ExecutionTime"]
        scores.append(held_out)

    return pd.concat(scores, ignore_index=True), pd.DataFrame(choices), pd.DataFrame(importances)


def compare_shortlists(scores):
    """Partition the two equally sized review lists within each project."""
    rows = []
    for project, tests in scores.groupby("project", sort=True):
        runtime_list = rank_tests(tests, RUNTIME).head(BUDGET).set_index("test_name")["flaky"]
        model_list = rank_tests(tests, TEXT_MODEL).head(BUDGET).set_index("test_name")["flaky"]
        shared = runtime_list.index.intersection(model_list.index)
        buckets = {
            "Both lists": runtime_list.loc[shared],
            "Runtime list only": runtime_list.drop(shared),
            "Model list only": model_list.drop(shared),
        }
        rows.extend(
            {"project": project, "group": group, "tests": len(labels),
             "known_flaky": int(labels.sum())}
            for group, labels in buckets.items()
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed_data.csv")
    parser.add_argument("--results", type=Path, default=ROOT / "results/final")
    args = parser.parse_args()

    data = load_dataset(args.data)
    scores, choices, importances = score_projects(data)
    assert len(scores) == len(data) and not scores.duplicated(["project", "test_name"]).any()
    assert scores[list(RANKING_NAMES[:-1])].notna().all().all()
    metrics = evaluate_budgets(scores)
    summary = summarize(metrics)
    args.results.mkdir(parents=True, exist_ok=True)
    outputs = {
        "summary": summary, "project_metrics": metrics, "paired_comparison": paired_comparison(metrics),
        "grid_choices": choices, "feature_importance": importances,
        "shortlist_overlap": compare_shortlists(scores),
    }
    for name, table in outputs.items():
        table.to_csv(args.results / f"{name}.csv", index=False)
    print(summary.loc[summary["budget"] == BUDGET, ["strategy", "total_found"]].to_string(index=False))


if __name__ == "__main__":
    main()
