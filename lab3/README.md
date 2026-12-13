# Lab 3. Artificial Bee Colony, Himmelblau with a constraint

Minimize f(x, y) = (x^2 + y - 11)^2 + (x + y^2 - 7)^2 for x, y in [-6, 6]
with the constraint g(x, y) = x + y >= 0 using the continuous ABC
(employed bees, onlookers, scouts). The task is the same as in lab 2 (PSO).
The constraint is handled by a penalty F = f + lambda * v^2, v = max(0, -(x + y)),
quadratic (constant lambda) or adaptive (lambda grows as lambda0 * exp(beta * t)).

## Run

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python main.py
python main.py --penalty quad --lam 100
python main.py --plot
python experiments.py
```

## Files

- `bee_colony.py` - Himmelblau function with the constraint violation, known minima and the ABC algorithm
- `main.py` - one run from the command line, `--plot` draws the contour map, the path of the best point, convergence of f and F, share of sources outside
- `experiments.py` - quadratic vs adaptive penalty, 20 seeds each, and PSO from `../lab2` with the same budget
