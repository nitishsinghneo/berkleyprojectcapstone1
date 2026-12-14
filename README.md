# Module 20.1 — Prioritizing flaky Java tests

**Initial report and exploratory data analysis**

## Research question

If a team can investigate only 50 tests before a release, can a model trained on other Java projects find more known flaky tests than starting with the longest-running ones?

A failed test that passes on a rerun can still take time to investigate. I picked 50 as a fixed limit so I could compare the approaches on a decision a release team actually has to make: which tests go on the list?

## Data

I used the [FlakeFlagger CSV](https://github.com/AlshammariA/FlakeFlagger/blob/main/flakiness-predicter/result/processed_data.csv), which has one row per test. It covers 22,236 tests from 24 Java projects and includes runtime, assertions, and code coverage. The study team used repeated runs to label flaky tests. A zero in the label column means they saw no flake in those runs. [Study methods](https://github.com/AlshammariA/FlakeFlagger)

## How I ran the comparison

I checked that each project and test pair was unique, removed the CSV’s exported row index, and counted missing values. I plotted runtime on a log scale because a few long tests stretch the raw scale. I used the upper Tukey fence to flag unusually long tests and kept them in the analysis. A test that runs for a long time is still a test the team may want to investigate.

For the first model, I used class-weighted logistic regression. I trained on 23 projects and ranked the tests in the one I’d held out, then repeated that for every project. In each round, I used only the training projects to calculate the medians for filling missing values and to scale the inputs. I also added flags for missing values so the model could distinguish a filled value from a recorded one.

I counted how many tests labeled flaky appeared in the first 50 reviews per project. I also reported precision at 50, the percentage of reviewed tests labeled flaky across all 1,200 reviews. I used the same review limit for the model, the runtime rule, and the expected result from random selection.

## Results

- **Flake rates differed sharply across projects.** The study labeled 811 tests flaky overall (3.65%). It found none in jimfs (0 of 212) and 116 of 187 in alluxio (62.03%).
- **Longer tests were more often labeled flaky.** The median recorded runtime was 0.905 for flaky tests and 0.033 for the other tests. Of the 3,344 tests flagged for unusually long runtime, 9.99% were labeled flaky. The rate for the remaining tests was 2.52%.
- **Three measurements had missing values.** Test length, assertion count, and covered-line count were each missing for 273 tests (1.23%). I kept those rows and filled the missing values during model training.

| Review strategy | Tests reviewed | Known flaky tests in the shortlist | Pooled precision at 50 |
| --- | ---: | ---: | ---: |
| Longest-running first | 1,200 | 229 | 19.08% |
| Logistic regression | 1,200 | 202 | 16.83% |
| Random selection (expected) | 1,200 | 104.53 | 8.71% |

For the same 1,200 reviews, the runtime rule put 27 more known flaky tests on the list than logistic regression. The model did better in 7 projects, tied in 11, and did worse in 6. That variation is worth keeping in view when I compare the next set of models. These counts tell me how the shortlists would have done on the study data. I’d need a live trial to find out whether they save engineering time.

## What changed since Module 16

I kept the question, dataset, and 50-test limit from the proposal. In this module I settled on holding out whole projects for evaluation and built the logistic regression baseline. In Module 24, I’ll compare the decision tree and ensemble models against both references and check whether words in test names improve the ranking.

## Run the notebook

Open [the EDA and baseline notebook](assignment-20-1/flaky-test-eda.ipynb) to see the saved results. To rerun it, use Python 3.11 or 3.12 with JupyterLab, pandas, NumPy, Matplotlib, and scikit-learn. Run all cells. The notebook uses the local CSV when available. Otherwise it downloads the file from GitHub and checks that it matches the copy used here.

[Word summary of findings](assignment-20-1/initial-report.docx)


## Other modules

- [Module 11.1 — Used-car price analysis](https://github.com/nitishsinghneo/berkleyproject)
- **Module 16 — Capstone proposal.** The proposal was submitted as text in the classroom.
- [Module 24.1 — Final capstone report](https://github.com/nitishsinghneo/berkleyprojectcapstone24)
