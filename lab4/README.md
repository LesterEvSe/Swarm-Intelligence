# Lab 4. Collision avoidance with artificial potential fields (APF)

Variant 12: scheme B, eps = 0.10, criterion for beta in part II: distance
(the largest minimum distance between robots, then the fewer steps).

- Run 4: robot 1 starts at (5, 0.1), robot 3 at (-5, 0).
- Run 5: robot 1 starts at (5, 0.1), robot 3 at (-5, 0.1).

Robots are discs of radius 0.5, neighbours are seen within radius 3.
Each step: attraction A = 0.2 (g - p), repulsion
B_ij = 4 (1/d - 1/3) (p_i - p_j) / d^3, side force beta * R90(B),
speed limited to 1, synchronous update with dt = 0.1, stop within 0.1
of the goal, at most 500 steps.

Own rule (part III): the total repulsion of a robot is multiplied by
max(1, m / 2), where m is the number of neighbours, and by
min(1, distance to the own goal / 1). Beta stays 0.5.

## Environment

Python 3.14.10, numpy 2.5.5, matplotlib 3.11.2 (`requirements.txt`).

## Run

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python main.py              # all 23 runs, tables of parts I-III
python main.py --part 2     # only one part
python main.py --plot 4     # trajectories of run 4 with a step slider
python main.py --plot 18    # run 18 (12 robots, beta = 1)
```

The plot opens on the last step. Left/right arrows move the slider by
1 step, up/down by 10, Home goes to step 0, End to the last step.

## Runs

| Runs  | Part | What                                              |
|-------|------|---------------------------------------------------|
| 1-5   | I    | basic APF, N = 4, shifts 0, 1e-4, 1e-2, 0.1, scheme B |
| 6-19  | II   | N = 4, 8, 12, beta = 0, 0.1, 0.5, 1, 2 (N = 4, beta = 0 is run 1) |
| 20-23 | III  | N = 14 and 16, beta = 0.5 without and with the own rule |

## Where are the results

- tables are printed by `python main.py` and saved to `results/runs.csv`;
- positions of all robots on every step of runs 4 and 5:
  `results/run4_positions.csv`, `results/run5_positions.csv`;
- plots are opened by `python main.py --plot <run>` (the same scale for all
  runs: starts, goals, arrows of motion, discs on the chosen step).

## Files

- `apf.py` - the model: forces, own rule, one run with all six indicators
- `runs.py` - conditions of all 23 runs
- `tables.py` - tables of parts I-III, self-checks, forces of run 1
- `save.py` - `results/*.csv`
- `plot.py` - trajectories of one run with a step slider
- `main.py` - command line
