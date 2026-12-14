import numpy as np

K_ATT = 0.2        # attraction gain
K_REP = 4.0        # repulsion gain
SENSE = 3.0        # interaction radius
DT = 0.1
V_MAX = 1.0
GOAL_TOL = 0.1
MAX_STEPS = 500
STALL_STEPS = 20   # last steps checked for a deadlock
STALL_MOVE = 1e-6

# own rule (part III)
CROWD = 2          # repulsion grows when there are more neighbours than this
GOAL_ZONE = 1.0    # repulsion fades inside this distance to the own goal

# robots 1-4 from the task table, the goal is the start of the opposite one
CROSS = np.array([[5.0, 0.0], [0.0, 5.0], [-5.0, 0.0], [0.0, -5.0]])


def circle(n, radius=5.0):
    angles = 2 * np.pi * np.arange(n) / n
    return radius * np.column_stack([np.cos(angles), np.sin(angles)])


def rotate90(vec):
    return np.array([-vec[1], vec[0]])


def attraction(pos, goal):
    return K_ATT * (goal - pos)


def repulsion(pos, other):
    diff = pos - other
    dist = np.linalg.norm(diff)
    return K_REP * (1 / dist - 1 / SENSE) * diff / dist**3


def limit_speed(force):
    return force / max(V_MAX, np.linalg.norm(force))


def own_scale(neighbours, goal_dist):
    """Own rule: more push in a crowd, less near the goal."""
    crowd = max(1, neighbours / CROWD)
    near_goal = min(1, goal_dist / GOAL_ZONE)
    return crowd * near_goal


def forces(i, pos, goal, beta, own_rule=False):
    """Attraction, total repulsion and side force of robot i."""
    att = attraction(pos[i], goal)
    rep = np.zeros(2)
    neighbours = 0

    for j in range(len(pos)):
        if j == i:
            continue
        dist = np.linalg.norm(pos[i] - pos[j])
        if 0 < dist <= SENSE:
            rep += repulsion(pos[i], pos[j])
            neighbours += 1

    if own_rule:
        goal_dist = np.linalg.norm(goal - pos[i])
        rep *= own_scale(neighbours, goal_dist)

    side = beta * rotate90(rep)
    return att, rep, side


def simulate(starts, goals, beta=0.0, own_rule=False):
    pos = np.array(starts, dtype=float)
    goals = np.array(goals, dtype=float)
    n = len(pos)

    path = [pos.copy()]
    arrived = np.zeros(n, dtype=bool)
    touching = set()
    collisions = 0
    min_dist = np.inf
    reason = None

    for step in range(1, MAX_STEPS + 1):
        old = pos.copy()

        # all velocities come from the old positions, then one update
        for i in range(n):
            if arrived[i]:
                continue
            att, rep, side = forces(i, old, goals[i], beta, own_rule)
            pos[i] = old[i] + DT * limit_speed(att + rep + side)

        path.append(pos.copy())
        goal_dist = np.linalg.norm(goals - pos, axis=1)
        arrived |= goal_dist <= GOAL_TOL

        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(pos[i] - pos[j])
                min_dist = min(min_dist, dist)

                # discs of radius 0.5 overlap
                if dist >= 1:
                    touching.discard((i, j))
                elif (i, j) not in touching:
                    touching.add((i, j))
                    collisions += 1

                if dist == 0:
                    reason = "Центри збіглися"

        if reason:
            break
        if arrived.all():
            reason = "Усі прибули"
            break

    path = np.array(path)
    if reason is None:
        last = path[-STALL_STEPS - 1:]
        shifts = np.diff(last, axis=0)
        moves = np.linalg.norm(shifts, axis=2)
        if (moves < STALL_MOVE).all():
            reason = "Заблоковано"
        else:
            reason = "Вичерпано ліміт кроків"

    return {
        "arrived": int(arrived.sum()),
        "collisions": collisions,
        "min_dist": min_dist,
        "steps": len(path) - 1,
        "reason": reason,
        "success": bool(arrived.all()) and collisions == 0,
        "path": path,
    }
