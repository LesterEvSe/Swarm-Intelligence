import argparse

from plot import plot
from runs import make_runs, run_one
from save import save
from tables import part1, part2, part3


def main():
    parser = argparse.ArgumentParser(description="APF, lab 4, variant 12")
    parser.add_argument("--part", type=int, choices=[1, 2, 3])
    parser.add_argument("--plot", type=int, help="run number to draw")
    parser.add_argument("--step", type=int, help="step shown on the plot")
    args = parser.parse_args()

    runs = make_runs()

    if args.plot:
        run = runs[args.plot]
        res = run_one(run)
        step = res["steps"] if args.step is None else args.step
        plot(args.plot, run, res, step)
        return

    results = {}
    for no, run in runs.items():
        results[no] = run_one(run)

    save(runs, results)

    parts = {1: part1, 2: part2, 3: part3}
    for number, show in parts.items():
        if args.part in (None, number):
            print(f"\n=== Частина {number} ===")
            show(runs, results)


if __name__ == "__main__":
    main()
