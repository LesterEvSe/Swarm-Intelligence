from apf import CROSS, circle, simulate

# variant 12: scheme B, eps = 0.10
EPS = 0.10
BETAS = [0, 0.1, 0.5, 1, 2]


def make_run(part, starts, goals, beta=0, own=False):
    return dict(part=part, starts=starts, goals=goals, beta=beta, own=own)


def part1_runs():
    runs = {}

    # runs 1-4: only robot 1 is moved up
    shifts = {1: 0.0, 2: 1e-4, 3: 1e-2, 4: EPS}
    for no, eps in shifts.items():
        starts = CROSS.copy()
        starts[0, 1] = eps
        runs[no] = make_run(1, starts, -CROSS)

    # run 5, scheme B: robots 1 and 3 are both moved up
    starts = CROSS.copy()
    starts[0, 1] = EPS
    starts[2, 1] = EPS
    runs[5] = make_run(1, starts, -CROSS)

    return runs


def part2_runs(no):
    runs = {}

    for n in (4, 8, 12):
        starts = CROSS if n == 4 else circle(n)

        for beta in BETAS:
            if n == 4 and beta == 0:
                continue  # the same as run 1

            runs[no] = make_run(2, starts, -starts, beta)
            no += 1

    return runs


def part3_runs(no):
    runs = {}

    for n in (14, 16):
        starts = circle(n)

        for own in (False, True):
            runs[no] = make_run(3, starts, -starts, 0.5, own)
            no += 1

    return runs


def make_runs():
    """All 23 runs by number: 1-5 part I, 6-19 part II, 20-23 part III."""
    runs = part1_runs()
    runs.update(part2_runs(no=6))
    runs.update(part3_runs(no=20))
    return runs


def run_one(run):
    return simulate(run["starts"], run["goals"], run["beta"], run["own"])


def algorithm(run):
    if run["own"]:
        return "власне правило"
    if run["beta"] == 0:
        return "APF"
    return "APF + обхід"
