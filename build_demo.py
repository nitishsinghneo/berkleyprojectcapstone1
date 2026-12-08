"""Build a self-contained HTML demo from the held-out scores."""

import json
from pathlib import Path

import pandas as pd

from evaluate import RANKING_NAMES

ROOT = Path(__file__).resolve().parent


def main():
    scores = pd.read_csv(ROOT / "results/held_out_scores.csv")
    projects = {}
    for project, tests in scores.groupby("project", sort=True):
        tests = tests.sort_values("test_name").reset_index(drop=True)
        rankings = {
            name: tests.sort_values([name, "test_name"], ascending=[False, True]).index.tolist()
            for name in RANKING_NAMES
        }
        projects[project] = {
            "tests": tests[["test_name", "flaky"]].values.tolist(),
            "rankings": rankings,
        }

    payload = json.dumps({"strategies": RANKING_NAMES, "projects": projects}, separators=(",", ":"))
    template = (ROOT / "demo_template.html").read_text()
    destination = ROOT / "results/demo.html"
    destination.write_text(template.replace("{{PROJECT_DATA}}", payload.replace("<", "\\u003c")))
    print(destination)


if __name__ == "__main__":
    main()
