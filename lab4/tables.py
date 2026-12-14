import numpy as np

from apf import forces, repulsion
from runs import algorithm, make_run, run_one

FORCE_STEP = 45   # run 1: robot 1 slows down here

HEADER = (f"{'№':>3} {'N':>3} {'алгоритм':<15} {'β':>4} {'прибуло':>8} "
          f"{'зіткн.':>6} {'мін. відст.':>11} {'крок':>5}  "
          f"{'причина':<23} успіх")


def point(p):
    return f"({p[0]:g}, {p[1]:g})"


def vector(v):
    v = np.round(v, 5) + 0.0  # no "-0.00000"
    return f"({v[0]:9.5f}, {v[1]:9.5f})"


def row(no, run, res):
    n = len(run["starts"])
    success = "так" if res["success"] else "ні"

    return (f"{no:>3} {n:>3} {algorithm(run):<15} {run['beta']:>4g} "
            f"{res['arrived']:>4}/{n:<3} {res['collisions']:>6} "
            f"{res['min_dist']:>11.4f} {res['steps']:>5}  "
            f"{res['reason']:<23} {success}")


# part I: five runs, self-checks, forces

def self_checks(res1):
    first = res1["path"][1][0]
    print("\nСамоперевірка 1: робот 1 після першого кроку запуску №1:",
          point(first))

    force = repulsion(np.array([2.0, 0.0]), np.array([0.0, 0.0]))
    size = np.linalg.norm(force)
    print("Самоперевірка 2: робот (2, 0), сусід (0, 0): B =",
          point(force) + f", |B| = {size:.6f},",
          f"1/6 = {1 / 6:.6f}")


def show_forces(run, res):
    pos = res["path"][FORCE_STEP]
    goal = run["goals"][0]
    att, rep, side = forces(0, pos, goal, run["beta"])
    total = att + rep + side

    print(f"\nЗапуск №1, крок {FORCE_STEP}, робот 1 у {vector(pos[0])}:")
    print(f"  {'A = 0.2 (g - p)':<26} = {vector(att)}")

    for j in range(1, len(pos)):
        dist = np.linalg.norm(pos[0] - pos[j])
        force = repulsion(pos[0], pos[j])
        label = f"B від робота {j + 1}, d = {dist:.4f}"
        print(f"  {label:<26} = {vector(force)}")

    print(f"  {'B = сума':<26} = {vector(rep)}")
    print(f"  {'F = A + B':<26} = {vector(total)}, "
          f"|F| = {np.linalg.norm(total):.6f}")


def part1(runs, results):
    print(f"{'№':>3}  {'старт 1':<13} {'старт 3':<13}")
    for no in range(1, 6):
        starts = runs[no]["starts"]
        print(f"{no:>3}  {point(starts[0]):<13} {point(starts[2]):<13}")

    print("\n" + HEADER)
    for no in range(1, 6):
        print(row(no, runs[no], results[no]))

    self_checks(results[1])
    show_forces(runs[1], results[1])


# part II: series of beta and the choice of beta

def group_by_size(runs):
    """Part II runs by N; for N = 4 and beta = 0 run 1 is reused."""
    groups = {4: [1]}

    for no, run in runs.items():
        if run["part"] != 2:
            continue

        n = len(run["starts"])
        groups.setdefault(n, []).append(no)

    return groups


def distance_first(res):
    # criterion B: larger min distance, then fewer steps
    return res["min_dist"], -res["steps"]


def print_choice(n, numbers, runs, results):
    good = [no for no in numbers if results[no]["success"]]
    if not good:
        print(f"N = {n:>2}: успішних запусків немає")
        return

    best = max(good, key=lambda no: distance_first(results[no]))
    fast = min(good, key=lambda no: results[no]["steps"])
    betas = [runs[no]["beta"] for no in good]

    print(f"N = {n:>2}: успішні β = {betas}, "
          f"обрано β = {runs[best]['beta']:g} "
          f"(мін. відст. {results[best]['min_dist']:.4f}, "
          f"кроків {results[best]['steps']}), "
          f"найшвидший β = {runs[fast]['beta']:g} "
          f"(кроків {results[fast]['steps']})")


def part2(runs, results):
    groups = group_by_size(runs)

    print(HEADER)
    for numbers in groups.values():
        for no in numbers:
            line = row(no, runs[no], results[no])
            if no == 1:
                line += "  (результат №1)"
            print(line)

        print()

    print("Критерій Б: найбільша мінімальна відстань, "
          "за рівності менше кроків")
    for n, numbers in groups.items():
        print_choice(n, numbers, runs, results)


# part III: own rule

def part3(runs, results):
    numbers = [no for no, run in runs.items() if run["part"] == 3]

    print(HEADER)
    for no in numbers:
        print(row(no, runs[no], results[no]))

    print("\nВідстань роботів до цілей на останньому кроці:")
    for no in numbers:
        last = results[no]["path"][-1]
        gap = np.linalg.norm(last - runs[no]["goals"], axis=1)
        print(f"{no:>3}: від {gap.min():.4f} до {gap.max():.4f}")

    # optional check of the own rule in the conditions of run 5
    run5 = runs[5]
    own5 = make_run(3, run5["starts"], run5["goals"], 0.5, own=True)
    res5 = run_one(own5)

    print()
    print(row(5, own5, res5), " (умови №5)")
