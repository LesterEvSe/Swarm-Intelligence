import csv
from pathlib import Path

from runs import algorithm

RESULTS = Path(__file__).parent / "results"


def save_runs(runs, results):
    """Conditions and six indicators of every run."""
    header = ["run", "N", "algorithm", "beta", "arrived", "collisions",
              "min_dist", "steps", "reason", "success"]

    with open(RESULTS / "runs.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)

        for no, run in runs.items():
            res = results[no]
            writer.writerow([no, len(run["starts"]), algorithm(run),
                             run["beta"], res["arrived"], res["collisions"],
                             f"{res['min_dist']:.6f}", res["steps"],
                             res["reason"], res["success"]])


def save_positions(no, path):
    """Positions of every robot on every step: step, x1, y1, x2, y2, ..."""
    header = ["step"]
    for i in range(1, path.shape[1] + 1):
        header += [f"x{i}", f"y{i}"]

    with open(RESULTS / f"run{no}_positions.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)

        for step, pos in enumerate(path):
            coords = [f"{v:.8f}" for v in pos.ravel()]
            writer.writerow([step] + coords)


def save(runs, results):
    RESULTS.mkdir(exist_ok=True)
    save_runs(runs, results)

    for no in (4, 5):
        save_positions(no, results[no]["path"])
