# Which 50 flaky Java tests should we investigate first?

When an automated test fails and then passes on the same code, someone still has to decide whether to investigate it. My Module 16 question was whether a model trained on other Java projects could help a release team find more known flaky tests in its first 50 reviews than starting with the longest-running tests.

Across 24 held-out projects, the runtime rule found 229 known flaky tests at that review budget. Logistic regression found 202, and random selection was expected to find about 105. Logistic regression did better in 7 projects, tied in 11, and did worse in 6.

The [Module 20.1 write-up](assignment-20-1/README.md) covers the data checks, plots, and first model. The [EDA notebook](assignment-20-1/flaky-test-eda.ipynb) contains the executed analysis. The [model comparison notebook](analysis.ipynb) also compares the tree, forest, and test-name features.

## Run locally

Use Python 3.11 or 3.12. From this project folder:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data
curl -fL \
  https://raw.githubusercontent.com/AlshammariA/FlakeFlagger/main/flakiness-predicter/result/processed_data.csv \
  -o data/processed_data.csv
python evaluate.py
python build_demo.py
```

Open `results/demo.html` in a browser. It is self-contained and works offline. Open `analysis.ipynb` in JupyterLab to inspect the charts and results. The notebook reads the files from `evaluate.py`, so rerun the evaluation first if the dataset or model configuration changes.

## Dataset and methods

The input is the public [FlakeFlagger processed research CSV](https://github.com/AlshammariA/FlakeFlagger/blob/main/flakiness-predicter/result/processed_data.csv). The [study repository](https://github.com/AlshammariA/FlakeFlagger) describes the rerun experiment. The setup command downloads the source file into `data/`. The evaluation records its SHA-256 in `results/dataset.json`.

- One row represents one test. The label indicates whether the source study observed flaky behavior. A negative label means no flakiness was observed under the study's protocol.
- I trained on 23 projects and scored the remaining one, then repeated that for every project. The inputs include runtime, test structure, and coverage. I used project IDs to split the data and test IDs to break score ties.
- I fixed the model settings for this pass. To check whether test names help, I compared logistic regression on the numeric inputs with the same model using numeric inputs and words from the test names.
- I compared review budgets of 25, 50, and 100 tests per project, or the full project if it had fewer tests. For random selection, I multiplied the review count by that project's observed flake rate. Average precision and recall use projects with at least one known flaky test. The counts of tests found include every project.
- Paired bootstrap ranges describe variation across the observed projects. The sample contains 24 historical Java projects. Findings on these projects do not establish time saved in production.

## Outputs

| Path | Contents |
| --- | --- |
| `results/summary.csv` | Aggregate yield and ranking metrics by strategy and budget |
| `results/project_metrics.csv` | Results for every strategy, review budget, and held-out project |
| `results/paired_comparison.csv` | Paired gains against the runtime rule and the text-feature comparison |
| `results/feature_importance.csv` | Held-out permutation importance for the numeric logistic model |
| `results/held_out_scores.csv` | One scored row per test with its historical label |
| `results/demo.html` | Interactive project, strategy, and budget picker |
