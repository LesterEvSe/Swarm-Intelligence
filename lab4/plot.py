import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from matplotlib.widgets import Slider

from runs import algorithm
from tables import point

LIMIT = 7   # the same scale on every plot


def title(no, run, res):
    n = len(run["starts"])

    params = f"β = {run['beta']:g}"
    if run["part"] == 1:
        params = (f"старт 1 {point(run['starts'][0])}, "
                  f"старт 3 {point(run['starts'][2])}")

    return (f"Запуск №{no} · {algorithm(run)} · N = {n} · {params}\n"
            f"прибуло {res['arrived']}/{n}, зіткнень {res['collisions']}, "
            f"мін. відстань {res['min_dist']:.4f}, "
            f"{res['reason'].lower()} на кроці {res['steps']}")


def draw_arrows(ax, track, color):
    """Arrows at 30 % and 65 % of the travelled distance."""
    steps = np.diff(track, axis=0)
    travelled = np.cumsum(np.linalg.norm(steps, axis=1))

    for share in (0.3, 0.65):
        k = np.searchsorted(travelled, share * travelled[-1])
        ax.annotate("", xy=track[k + 1], xytext=track[k],
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5))


def draw_robot(ax, i, track, goal, color):
    """Path, start with the robot number, goal and direction of one robot."""
    start = track[0]

    ax.plot(track[:, 0], track[:, 1], color=color, linewidth=1)
    ax.plot(*start, "o", color=color, markersize=7)
    ax.text(*start * 1.13, str(i + 1), ha="center", va="center")
    ax.plot(*goal, "x", color=color, markersize=9, markeredgewidth=2)

    draw_arrows(ax, track, color)


def setup_axes(ax):
    ax.plot([], [], "ko", label="старт")
    ax.plot([], [], "kx", markeredgewidth=2, label="ціль")
    ax.legend(loc="upper right")

    ax.set_xlim(-LIMIT, LIMIT)
    ax.set_ylim(-LIMIT, LIMIT)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)


def plot(no, run, res, step):
    path = res["path"]
    n = path.shape[1]
    colors = plt.cm.turbo(np.linspace(0.05, 0.95, n))

    fig = plt.figure(figsize=(8, 8.8))
    fig.canvas.manager.set_window_title(f"APF run {no}")
    fig.suptitle(title(no, run, res), fontsize=11)
    ax = fig.add_axes([0.08, 0.1, 0.88, 0.76])
    slider_ax = fig.add_axes([0.15, 0.03, 0.7, 0.03])

    discs = []
    for i in range(n):
        draw_robot(ax, i, path[:, i], run["goals"][i], colors[i])

        disc = Circle(path[step, i], 0.5, facecolor=colors[i], alpha=0.35,
                      edgecolor="black")
        ax.add_patch(disc)
        discs.append(disc)

    setup_axes(ax)

    # the slider moves the discs to the chosen step
    def show(value):
        k = int(value)
        for i, disc in enumerate(discs):
            disc.center = path[k, i]

        ax.set_title(f"крок {k}")
        fig.canvas.draw_idle()

    slider = Slider(slider_ax, "крок", 0, len(path) - 1, valinit=step,
                    valstep=1)
    slider.on_changed(show)
    show(step)

    # arrows: 1 step, up/down: 10, Home: start, End: last step
    last = len(path) - 1

    def on_key(event):
        moves = {"right": 1, "left": -1, "up": 10, "down": -10}
        if event.key == "home":
            slider.set_val(0)
        elif event.key == "end":
            slider.set_val(last)
        elif event.key in moves:
            value = slider.val + moves[event.key]
            slider.set_val(min(max(value, 0), last))

    # these keys are matplotlib navigation keys by default
    for name in ["keymap.back", "keymap.forward", "keymap.home"]:
        plt.rcParams[name] = []
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()
