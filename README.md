# Which 50 Java tests should we investigate first?

When a failed test passes on a rerun of the same code, the build can go green and the team still has a problem. Someone has to decide whether to spend time investigating it. I wanted to see which tests a release team should look at first if it has room for only 50 reviews.

**I’d start with the longest-running tests.** Across 24 Java projects, that rule put 229 tests with a history of intermittent failures on the review list. The best model I tried put 211 on the list. Picking at random would be expected to put about 105 on the list.

## Notebooks

1. [Data checks and first model](assignment-20-1/flaky-test-eda.ipynb)
2. [Final model comparison and project-by-project results](final-analysis.ipynb)

## Data and what the model returns

I used 22,236 tests from 24 open-source Java projects in the FlakeFlagger study. The researchers ran the tests repeatedly and labeled 811 flaky after observing both passing and failing results. I used one study so the projects would share a labeling protocol. The data includes execution time, assertion counts, coverage, and test names. [FlakeFlagger study and data](https://github.com/AlshammariA/FlakeFlagger)

![Runtime distributions for known flaky tests and other tests](results/final/runtime-by-label.png)

The chart uses a log scale so short and long tests are both visible. The median recorded runtime was 0.905 for known flaky tests and 0.033 for tests with no observed flake. That gave me a simple rule to compare with the models.

This is supervised classification. The model learns from the study’s labels and gives each test a score. I sort by that score to build the review list.

## How I prepared the data and compared the models

I removed the CSV’s exported row index and checked for duplicate project and test IDs. Three fields were each missing for 273 tests. I kept those rows, filled the missing values using medians from the training data, and added flags for the missing entries. I scaled the numeric inputs for logistic regression. For the version that uses test names, I split names into words and gave more weight to words that were uncommon across names.

I compared two versions of logistic regression, a decision tree, and a random forest. I held one project out at a time. I tried different settings on the other 23 projects and used the selected model to rank the tests in the project I’d set aside. I counted how many known flaky tests made the first 50 reviews because that’s the limit I set for a release team. Every approach got the same 50 slots per project, for 1,200 reviews per approach.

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

## Where the lists differed

The two lists shared 501 of their 1,200 picks. The model put 87 known flaky tests on its list that the runtime rule passed over. The runtime rule put 105 on its list that the model passed over. That’s where I’d focus a pilot. The two approaches surface different tests, and combining the complete lists would take more reviews.

## What I’d try on a release team

I’d build the first manual review queue from the runtimes the team already records. For a few releases, I’d also run the model alongside it. I’d review the same number of unique picks from each list and record how many investigations confirm an intermittent failure and how long they take. The study compares the lists at the same number of reviews. A pilot would compare them on engineering time as well.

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
