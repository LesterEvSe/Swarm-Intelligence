import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bee_colony import ABC

# PSO from lab2 for the comparison
sys.path.append(str(Path(__file__).resolve().parent.parent / "lab2"))
from pso import PSO, Params  # noqa: E402

SEEDS = range(1, 21)
QUAD = dict(penalty="quad", lam=100.0)
ADAPT = dict(penalty="adapt", lam=0.01, beta=0.05)
EXPERIMENTS = [
    ("quad", "abc", QUAD),
    ("adapt", "abc", ADAPT),
    ("pso-quad", "pso", QUAD),
    ("quad-inf", "abc", dict(QUAD, init="infeasible")),
    ("adapt-inf", "abc", dict(ADAPT, init="infeasible")),
    ("pso-quad-inf", "pso", dict(QUAD, init="infeasible")),
]
COLORS = {"quad": "#2a78d6", "adapt": "#eb6834", "pso-quad": "#8a8984"}


def make(algo, seed, settings):
    if algo == "abc":
        return ABC(seed=seed, **settings)

    # same budget: 30 particles, 200 iterations
    return PSO(Params(iterations=200, seed=seed, **settings))


def run_series(algo, settings):
    runs = []

    for seed in SEEDS:
        opt = make(algo, seed, settings)
        t0 = time.perf_counter()
        last = opt.run()
        seconds = time.perf_counter() - t0

        hit = opt.hit_iteration()
        hit_evals = None
        if hit is not None:
            # PSO does 30 evaluations on every iteration
            hit_evals = opt.history[hit].get("evals", 30 * (hit + 1))

        # first iteration with a feasible best point
        exit_at = next(h["t"] for h in opt.history if h["v"] == 0)

        runs.append({
            "f": last["f"],
            "v": last["v"],
            "hit": hit,
            "hit_evals": hit_evals,
            "exit": exit_at,
            "ms": 1000 * seconds,
            "curve_f": [h["f"] for h in opt.history],
            "curve_F": [h["F"] for h in opt.history],
        })

    return runs


def print_row(name, runs):
    f = np.array([r["f"] for r in runs])
    outside = sum(r["v"] > 0 for r in runs)
    hits = [r["hit"] for r in runs if r["hit"] is not None]
    hit_evals = [r["hit_evals"] for r in runs if r["hit"] is not None]
    exits = [r["exit"] for r in runs]
    ms = [r["ms"] for r in runs]

    print(f"{name:<13} {f.min():>9.2e} {f.mean():>10.2e} ± {f.std():<8.2e} "
          f"{outside:>4} {len(hits):>6} {np.mean(hits):>6.1f} "
          f"{np.mean(hit_evals):>6.0f} {np.mean(exits):>5.1f} "
          f"{np.mean(ms):>7.1f}", flush=True)


def plot_medians(results):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    fig.canvas.manager.set_window_title("ABC experiments")
    groups = [("Старт у всій області", ""),
              ("Старт лише в x + y < 0", "-inf")]

    for ax, (title, suffix) in zip(axes, groups):
        for key, color in COLORS.items():
            name = key + suffix
            runs = results[name]
            f = np.median([r["curve_f"] for r in runs], axis=0)
            big_f = np.median([r["curve_F"] for r in runs], axis=0)

            # F of PSO with lambda = 100 is the same as f, so only f is drawn
            if not name.startswith("pso"):
                ax.semilogy(big_f, color=color, linewidth=2, linestyle="--",
                            label=f"{name}: F")
            ax.semilogy(f, color=color, label=f"{name}: f")

        ax.set_title(title)
        ax.set_xlabel("ітерація")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("медіана best-so-far за 20 прогонами")
    fig.tight_layout()
    plt.show()


def main():
    print("20 прогонів (seed 1-20), ABC: SN=15 (бджіл 30), limit=20, "
          "ітерацій 200; PSO з ЛР2: 30 частинок, 200 ітер.")
    print("quad: λ=100, adapt: λ(t)=0.01·exp(0.05t), -inf: старт у x+y<0")
    print(f"{'налаштування':<13} {'best f':>9} {'mean f ± std':>21} "
          f"{'v>0':>4} {'f<1e-4':>6} {'ітер.':>6} {'оцінок':>6} "
          f"{'вихід':>5} {'час, мс':>7}")

    results = {}
    for name, algo, settings in EXPERIMENTS:
        results[name] = run_series(algo, settings)
        print_row(name, results[name])

    plot_medians(results)


if __name__ == "__main__":
    main()
