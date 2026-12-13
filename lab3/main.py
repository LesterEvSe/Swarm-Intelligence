import argparse
import time

import matplotlib.pyplot as plt
import numpy as np

from bee_colony import ABC, HIGH, LOW, MINIMA, evaluate

SHOW = [0, 1, 2, 5, 10, 20, 50, 100, 150, 200]


def draw_map(fig, ax, colony):
    xs = np.linspace(LOW, HIGH, 400)
    x, y = np.meshgrid(xs, xs)
    f, _ = evaluate(np.dstack([x, y]))
    level = np.log10(1 + f)

    heat = ax.contourf(x, y, level, levels=30)
    fig.colorbar(heat, ax=ax, label="lg(1 + f)")
    ax.contour(x, y, level, levels=12, colors="white", linewidths=0.4)

    # infeasible half-plane x + y < 0
    ax.fill([LOW, HIGH, LOW], [HIGH, LOW, LOW], hatch="//",
            facecolor="none", edgecolor="white", alpha=0.35)

    ax.plot(MINIMA[:, 0], MINIMA[:, 1], "w*", markersize=14,
            markeredgecolor="black", label="мінімуми f = 0")
    for k, (mx, my) in enumerate(MINIMA, start=1):
        ax.annotate(f"M{k}", (mx, my), xytext=(8, 8),
                    textcoords="offset points", color="white",
                    fontweight="bold")

    path = np.array([h["best"] for h in colony.history])
    ax.plot(path[:, 0], path[:, 1], "r.-", label="траєкторія найкращої точки")
    ax.plot(colony.foods[:, 0], colony.foods[:, 1], "o", color="orange",
            markeredgecolor="black", label="джерела")

    last = colony.history[-1]
    x, y = last["best"]
    ax.set_title(f"Ітерація {last['t']}\n"
                 f"найкраще = ({x:.4f}, {y:.4f}), f = {last['f']:.2e}")
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=8)


def draw_convergence(ax, colony):
    its = [h["t"] for h in colony.history]
    big_f = [h["F"] for h in colony.history]
    f = [h["f"] for h in colony.history]

    ax.semilogy(its, big_f, linewidth=2.5, label="F = f + P")
    ax.semilogy(its, f, label="f без штрафу")
    ax.set_title("Збіжність найкращої точки (best-so-far)")
    ax.grid(alpha=0.3)
    ax.legend()


def draw_outside(ax, colony):
    its = [h["t"] for h in colony.history]
    outside = [100 * h["outside"] for h in colony.history]
    lam = [h["lam"] for h in colony.history]

    ax.plot(its, outside, color="green", label="джерел з x + y < 0, %")
    ax.set_ylim(0, 100)
    ax.set_xlabel("ітерація")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")

    # lambda grows exponentially, so it has its own log axis
    right = ax.twinx()
    right.semilogy(its, lam, "--", color="gray", label="λ(t)")
    right.set_ylim(1e-3, 1e3)
    right.legend(loc="upper right")


def plot(colony, title):
    layout = [["map", "conv"],
              ["map", "out"]]
    fig, ax = plt.subplot_mosaic(layout, figsize=(14, 7.5),
                                 width_ratios=[1.1, 1], layout="constrained")
    fig.get_layout_engine().set(w_pad=0.15, h_pad=0.15)
    fig.canvas.manager.set_window_title("ABC Himmelblau")
    fig.suptitle(title, fontweight="bold")

    draw_map(fig, ax["map"], colony)
    draw_convergence(ax["conv"], colony)
    draw_outside(ax["out"], colony)
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="ABC, Himmelblau, x + y >= 0")
    parser.add_argument("--sources", type=int, default=15)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--penalty", default="adapt",
                        choices=["quad", "adapt"])
    parser.add_argument("--lam", type=float, default=0.01)
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--init", default="all", choices=["all", "infeasible"])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    print(vars(args))

    colony = ABC(args.sources, args.iters, args.limit, args.penalty,
                 args.lam, args.beta, args.init, args.seed)
    t0 = time.perf_counter()
    colony.run()
    ms = 1000 * (time.perf_counter() - t0)

    print(f"\n{'ітер.':>5} {'λ':>9} {'x':>9} {'y':>9} {'f':>10} "
          f"{'F':>10} {'поза, %':>8}")
    for h in colony.history:
        if h["t"] not in SHOW and h["t"] != args.iters:
            continue

        x, y = h["best"]
        print(f"{h['t']:>5} {h['lam']:>9.3f} {x:>9.5f} {y:>9.5f} "
              f"{h['f']:>10.3e} {h['F']:>10.3e} {100 * h['outside']:>8.0f}")

    best = colony.history[-1]
    x, y = best["best"]
    print(f"\nРозв'язок: x = {x:.6f}, y = {y:.6f}")
    print(f"f(x, y) = {best['f']:.3e}, g(x, y) = x + y = {x + y:.6f}, "
          f"порушення v = {best['v']:.3f}")

    # compare with the known minima
    dist = np.linalg.norm(MINIMA - best["best"], axis=1)
    k = dist.argmin()
    mx, my = MINIMA[k]
    print(f"Найближчий мінімум M{k + 1} = ({mx:.6f}, {my:.6f}), "
          f"відстань {dist[k]:.2e}")

    hit = colony.hit_iteration()
    if hit is not None:
        evals = colony.history[hit]["evals"]
        print(f"f < 1e-4 у допустимій точці з ітерації {hit}, "
              f"оцінок f: {evals}")
    print(f"Розвідників: {colony.scouts}, усього оцінок f: "
          f"{colony.evaluations}, час {ms:.1f} мс")

    if args.plot:
        if args.penalty == "quad":
            penalty = f"квадратичний штраф λ = {args.lam:g}"
        else:
            penalty = f"адаптивний штраф λ0 = {args.lam:g}, β = {args.beta:g}"
        title = (f"ABC · {penalty} · SN = {args.sources} · "
                 f"limit = {args.limit} · seed {args.seed}")
        plot(colony, title)


if __name__ == "__main__":
    main()
