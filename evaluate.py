"""Rank Java tests within held-out projects and evaluate fixed review budgets."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
BUDGETS = (25, 50, 100)
RANDOM = "Random selection"
RUNTIME = "Longest-running first"
RANKING_NAMES = ("Logistic regression", "Decision tree", "Random forest",
                 "Logistic regression + test names", RUNTIME)
NUMERIC = [
    "assertion-roulette", "conditional-test-logic", "eager-test", "fire-and-forget",
    "indirect-testing", "mystery-guest", "resource-optimism", "test-run-war",
    "testLength", "numAsserts", "numCoveredLines", "ExecutionTime",
    "projectSourceLinesCovered", "projectSourceClassesCovered", "num_third_party_libs",
]
IDENTIFIERS = ["project", "test_name", "testMethodName"]


def load_dataset(path):
    data = pd.read_csv(path, usecols=[*IDENTIFIERS, "flaky", *NUMERIC])
    if data[IDENTIFIERS[:2]].isna().any().any() or data.duplicated(IDENTIFIERS[:2]).any():
        raise ValueError("Each row must have a unique project and test identifier.")
    if set(data["flaky"]) != {0, 1}:
        raise ValueError("Expected integer flakiness labels 0 and 1.")
    data[NUMERIC] = data[NUMERIC].apply(pd.to_numeric, errors="coerce")
    return data


def tokenize_method_name(name):
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", str(name))
    return re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name).replace("_", " ").lower()


def build_models():
    scaled = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    unscaled = SimpleImputer(strategy="median", add_indicator=True)
    numeric_logistic = ColumnTransformer([("measurements", scaled, NUMERIC)])
    numeric_tree = ColumnTransformer([("measurements", unscaled, NUMERIC)])
    with_text = ColumnTransformer([
        ("measurements", scaled, NUMERIC),
        ("name", TfidfVectorizer(preprocessor=tokenize_method_name, lowercase=False,
                                 token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
                                 min_df=3, max_features=3000), "testMethodName"),
    ])

    return {
        "Logistic regression": make_pipeline(
            numeric_logistic, LogisticRegression(class_weight="balanced", max_iter=1000)
        ),
        "Decision tree": make_pipeline(
            numeric_tree, DecisionTreeClassifier(max_depth=4, min_samples_leaf=30,
                                                class_weight="balanced", random_state=42)
        ),
        "Random forest": make_pipeline(
            numeric_tree, RandomForestClassifier(n_estimators=60, max_depth=12, min_samples_leaf=5,
                                                 class_weight="balanced_subsample", random_state=42,
                                                 n_jobs=1)
        ),
        "Logistic regression + test names": make_pipeline(
            with_text, LogisticRegression(class_weight="balanced", max_iter=1000)
        ),
    }


def score_held_out_projects(data):
    predictors = data[[*NUMERIC, "testMethodName"]].copy()
    predictors["testMethodName"] = predictors["testMethodName"].fillna("")
    outcomes = data["flaky"]
    scores, importances = [], []
    for train, test in LeaveOneGroupOut().split(predictors, outcomes, data["project"]):
        held_out = data.iloc[test][["project", "test_name", "ExecutionTime", "flaky"]].copy()
        project = held_out["project"].iloc[0]
        print(f"Evaluating {project} ({len(test):,} tests)", flush=True)
        test_predictors = predictors.iloc[test]
        test_outcomes = outcomes.iloc[test]
        for name, model in build_models().items():
            model.fit(predictors.iloc[train], outcomes.iloc[train])
            held_out[name] = model.predict_proba(test_predictors)[:, 1]
            if name == "Logistic regression" and test_outcomes.any():
                importance = permutation_importance(
                    model, test_predictors[NUMERIC], test_outcomes,
                    scoring="average_precision", n_repeats=5, random_state=42,
                )
                importances.extend(
                    {"project": project, "feature": feature, "average_precision_drop": float(drop)}
                    for feature, drop in zip(NUMERIC, importance.importances_mean, strict=True)
                )
        held_out[RUNTIME] = held_out["ExecutionTime"]
        scores.append(held_out)

    return pd.concat(scores, ignore_index=True), pd.DataFrame(importances)


def rank_tests(tests, strategy):
    return tests.sort_values([strategy, "test_name"], ascending=[False, True])


def evaluate_budgets(scores):
    rows = []
    for project, tests in scores.groupby("project", sort=True):
        population, positives = len(tests), int(tests["flaky"].sum())
        for strategy in (*RANKING_NAMES, RANDOM):
            if strategy == RANDOM:
                ranking, average_precision = None, None
            else:
                ranking = rank_tests(tests, strategy)
                average_precision = (
                    average_precision_score(tests["flaky"], tests[strategy].fillna(-1))
                    if positives else None
                )
            for budget in BUDGETS:
                reviews = min(budget, population)
                found = (reviews * positives / population if ranking is None
                         else int(ranking.head(reviews)["flaky"].sum()))
                rows.append({
                    "project": project, "strategy": strategy, "budget": budget,
                    "reviews": reviews, "known_flaky": positives, "found": found,
                    "precision": found / reviews,
                    "recall": found / positives if positives else None,
                    "average_precision": average_precision,
                })
    return pd.DataFrame(rows)


def summarize(metrics):
    overall = metrics.groupby(["strategy", "budget"], sort=False).agg(
        projects=("project", "nunique"),
        total_reviews=("reviews", "sum"),
        total_found=("found", "sum"),
        mean_project_precision=("precision", "mean"),
        mean_project_recall=("recall", "mean"),
        mean_project_average_precision=("average_precision", "mean"),
    ).reset_index()
    overall["found_per_100_reviews"] = 100 * overall["total_found"] / overall["total_reviews"]
    return overall.sort_values(["budget", "total_found"], ascending=[True, False])


def paired_comparison(metrics):
    """Summarize matched gains with projects, rather than tests, as sampling units."""
    counts = metrics.pivot(index=["budget", "project"], columns="strategy", values="found")
    rows = []
    rng = np.random.default_rng(42)
    for budget in BUDGETS:
        project_counts = counts.loc[budget]
        samples = rng.integers(0, len(project_counts), size=(3000, len(project_counts)))
        comparisons = [(name, RUNTIME) for name in RANKING_NAMES if name != RUNTIME]
        comparisons += [("Logistic regression + test names", "Logistic regression")]
        for strategy, comparator in comparisons:
            difference = (project_counts[strategy] - project_counts[comparator]).to_numpy()
            low, high = np.quantile(difference[samples].mean(axis=1), [0.025, 0.975])
            rows.append({
                "budget": budget, "strategy": strategy, "comparator": comparator,
                "projects_better": int((difference > 0).sum()),
                "projects_tied": int((difference == 0).sum()),
                "projects_worse": int((difference < 0).sum()),
                "mean_gain_per_project": difference.mean(),
                "bootstrap_low": low, "bootstrap_high": high,
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed_data.csv")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    options = parser.parse_args()
    data = load_dataset(options.data)
    scores, importances = score_held_out_projects(data)
    metrics = evaluate_budgets(scores)
    summary = summarize(metrics)
    options.results.mkdir(parents=True, exist_ok=True)
    scores.to_csv(options.results / "held_out_scores.csv", index=False)
    metrics.to_csv(options.results / "project_metrics.csv", index=False)
    summary.to_csv(options.results / "summary.csv", index=False)
    paired_comparison(metrics).to_csv(options.results / "paired_comparison.csv", index=False)
    importances.to_csv(options.results / "feature_importance.csv", index=False)
    metadata = {
        "tests": len(data), "projects": data["project"].nunique(),
        "labeled_flaky": int(data["flaky"].sum()),
        "source_sha256": hashlib.sha256(options.data.read_bytes()).hexdigest(),
    }
    (options.results / "dataset.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(summary.loc[summary["budget"] == 50,
                      ["strategy", "total_found", "found_per_100_reviews"]].to_string(index=False))


if __name__ == "__main__":
    main()
