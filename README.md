# Which 50 Java tests should we investigate first?

A test that fails and then passes on the same code still leaves someone with a decision. Is it worth investigating before the release? I wanted to know whether a model trained on other Java projects could help a team pick the first 50 tests to look at.

**Start with the longest-running tests.** In this study, that rule found more known flaky tests than any of the models I tried, at each of the three review limits. At 50 reviews per project, it put **229** known flaky tests on the list. The best tuned model put **211** on the list, and random selection would be expected to find about **105**.

## What I looked at

I used 22,236 tests from 24 open-source Java projects. In repeated runs, the researchers tagged 811 tests as flaky. Rates varied widely across projects. Tests labeled flaky also had much longer recorded runtimes overall, which gave me a simple rule worth testing. [FlakeFlagger study and data](https://github.com/AlshammariA/FlakeFlagger)

For each round, I set one project aside. I used the other 23 to tune the models, then ranked the tests in the project I’d held out. I repeated that for all 24 projects. Every approach had the same review limit, so the comparison answers a practical question: how many known flaky tests would we put in front of the team for the same number of reviews?

## Results

| How I ordered the review list | Known flaky tests found in 1,200 reviews | Found per 100 reviews |
| --- | ---: | ---: |
| Longest-running tests first | **229** | **19.1** |
| Logistic regression with test names | 211 | 17.6 |
| Logistic regression with numeric measurements | 196 | 16.3 |
| Random forest | 183 | 15.3 |
| Decision tree | 123 | 10.3 |
| Random selection (expected) | 104.5 | 8.7 |

The same runtime rule led at 25 and 100 reviews per project. At 50, adding words from test names helped the tuned logistic regression find 15 more known flaky tests than its numeric-only version. That was also 9 more than the original Module 20 model, which found 202. The random forest was better at ordering the full list on average, but fewer known flaky tests made it into its first 50. For this decision, the first 50 matter most.

The strongest model did better than the runtime rule on 7 projects, tied on 8, and did worse on 9. Resampling the 24 projects gave a rough range from about 3 fewer to 1 more known flaky test per project. The result is enough to choose a starting rule for a pilot. The size of the gap on a new codebase is still uncertain.

## What I’d do next

- **Use the runtime rule to start a manual review queue.** Build the list from runtime measurements the team already has, then investigate from the top. A place on the list is a prompt to look more closely.
- **Track what the team confirms and how long it takes.** Over several releases, record the review time and how many tests reproduce an intermittent failure. This study measured what made the shortlist in historical data. The pilot would measure whether the list actually saves engineering time.
- **Revisit the model if the runtime rule struggles on your codebase.** Compare both lists at the same review limit. Keep the model only if it finds enough extra flaky tests to justify collecting and maintaining the additional inputs.

## Notebooks

1. [Data checks and first model](assignment-20-1/flaky-test-eda.ipynb) covers class balance, missing values, runtime outliers, and the Module 20 baseline.
2. [Final model comparison](final-analysis.ipynb) covers the grid search, held-out results, project-by-project differences, and which measurements the numeric model used.

## Reproduce the results

Use Python 3.11 or 3.12. From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data
curl -fL \
  https://raw.githubusercontent.com/AlshammariA/FlakeFlagger/main/flakiness-predicter/result/processed_data.csv \
  -o data/processed_data.csv
python final_evaluation.py
jupyter lab
```

Open `final-analysis.ipynb` and run all cells. The final evaluation writes its result tables to `results/final/`. The earlier [Module 20.1 submission](assignment-20-1/) and [untuned model comparison](analysis.ipynb) show how the work developed.
