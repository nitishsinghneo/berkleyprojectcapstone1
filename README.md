# Which 50 Java tests should we investigate first?

When a failed test passes on a rerun of the same code, the build can go green and the team still has a problem. Someone has to decide whether to spend time investigating it. I wanted to see which tests a release team should look at first if it has room for only 50 reviews.

**I’d start with the longest-running tests.** Across 24 Java projects, that rule put 229 tests with a history of intermittent failures on the review list. The best model I tried put 211 on the list. Picking at random would be expected to put about 105 on the list.

## Notebooks

1. [Data checks and first model](assignment-20-1/flaky-test-eda.ipynb)
2. [Final model comparison and project-by-project results](final-analysis.ipynb)

## How I checked

I used 22,236 tests from the FlakeFlagger study. The researchers ran the tests repeatedly and labeled 811 flaky after observing both passing and failing results. In my first look at the data, tests labeled flaky tended to run longer. That gave me a rule I could compare with the models. [FlakeFlagger study and data](https://github.com/AlshammariA/FlakeFlagger)

I set one project aside, tuned the models on the other 23, and used them to rank the tests in the project I’d held out. I repeated that for every project. Each approach got the same 50 review slots per project, for 1,200 reviews in total.

## What made it onto the lists

| How I ordered the list | Known flaky tests in the first 50 per project |
| --- | ---: |
| Longest-running tests first | **229** |
| Logistic regression using test measurements and words from test names | 211 |
| Logistic regression using test measurements alone | 196 |
| Random forest | 183 |
| Decision tree | 123 |
| Random selection (expected) | 104.5 |

The runtime rule also led at review limits of 25 and 100. At 50, the best model did better in 7 projects, tied in 8, and did worse in 9. The difference could be substantial. It put 13 more known flaky tests on the list in `ambari` and 16 fewer in `alluxio`.

I recalculated the overall result 24 times, leaving out a different project each time. The runtime rule still led every time, by 2 to 31 tests. That helps explain my choice for this dataset. For a different codebase, I’d measure how the two lists compare before picking one to use regularly.

## What I’d try on a release team

I’d start a manual review queue using the runtimes the team already records. For a few releases, I’d track how many investigations confirm an intermittent failure and how much engineering time they take. I’d keep the model’s list alongside it for comparison. The study tells me what would have made the shortlist. The trial would tell the team whether either approach makes better use of its time.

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
