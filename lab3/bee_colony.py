import numpy as np

LOW = -6.0
HIGH = 6.0

# minima without the constraint, f = 0; M3 is outside x + y >= 0
MINIMA = np.array([
    [3.0, 2.0],
    [-2.805118, 3.131312],
    [-3.779310, -3.283186],
    [3.584428, -1.848126],
])


def himmelblau(x, y):
    return (x * x + y - 11) ** 2 + (x + y * y - 7) ** 2


def evaluate(points):
    x = points[..., 0]
    y = points[..., 1]
    v = np.maximum(0.0, -(x + y))
    return himmelblau(x, y), v


# the same for one point, plain floats are faster here than numpy
def evaluate_point(x, y):
    return himmelblau(x, y), max(0.0, -(x + y))


class ABC:
    def __init__(self, sources=15, iterations=200, limit=20, penalty="adapt",
                 lam=0.01, beta=0.05, init="all", seed=1):
        self.n = sources
        self.iterations = iterations
        self.limit = limit
        self.penalty = penalty
        self.lam = lam
        self.beta = beta
        self.rng = np.random.default_rng(seed)

        self.foods = self.rng.uniform(LOW, HIGH, (sources, 2))
        if init == "infeasible":
            bad = self.foods.sum(axis=1) >= 0
            while bad.any():
                self.foods[bad] = self.rng.uniform(LOW, HIGH, (bad.sum(), 2))
                bad = self.foods.sum(axis=1) >= 0

        self.f, self.v = evaluate(self.foods)
        self.trials = np.zeros(sources, dtype=int)
        self.evaluations = sources
        self.scouts = 0

        # best-so-far is kept apart, a scout can throw away the best source
        self.best_f = np.inf
        self.best_v = 0.0
        self.remember_best(self.lam_at(0))
        self.history = []
        self.record(0)

    def lam_at(self, t):
        if self.penalty == "quad":
            return self.lam

        # return self.lam * (1 + self.beta * t)
        return self.lam * np.exp(self.beta * t)

    def remember_best(self, lam):
        # F is recomputed with the current lambda, it grows in adaptive mode
        fit = self.f + lam * self.v ** 2
        g = fit.argmin()
        if fit[g] < self.best_f + lam * self.best_v ** 2:
            self.best = self.foods[g].copy()
            self.best_f = self.f[g]
            self.best_v = self.v[g]

    def record(self, t):
        lam = self.lam_at(t)
        self.history.append({
            "t": t,
            "lam": lam,
            "pos": self.foods.copy(),
            "best": self.best,
            "f": self.best_f,
            "v": self.best_v,
            "F": self.best_f + lam * self.best_v ** 2,
            "outside": np.mean(self.v > 0),
            "evals": self.evaluations,
        })

    def try_neighbour(self, i, lam):
        k = self.rng.integers(self.n - 1)
        if k >= i:
            k += 1

        j = self.rng.integers(2)
        phi = self.rng.uniform(-1, 1)

        new = self.foods[i].tolist()
        new[j] += phi * (new[j] - self.foods[k, j].item())
        new[j] = min(max(new[j], LOW), HIGH)

        f, v = evaluate_point(*new)
        self.evaluations += 1

        # greedy selection between the source and the new point
        if f + lam * v ** 2 < self.f[i] + lam * self.v[i] ** 2:
            self.foods[i] = new
            self.f[i] = f
            self.v[i] = v
            self.trials[i] = 0
        else:
            self.trials[i] += 1

    def step(self, t):
        lam = self.lam_at(t)

        # employed bees: one bee for every source
        for i in range(self.n):
            self.try_neighbour(i, lam)

        # onlookers choose sources by fitness 1 / (1 + F)
        fitness = 1 / (1 + self.f + lam * self.v ** 2)
        prob = fitness / fitness.sum()
        for i in self.rng.choice(self.n, size=self.n, p=prob):
            self.try_neighbour(i, lam)

        self.remember_best(lam)

        # scout: the most exhausted source becomes a random point
        i = self.trials.argmax()
        if self.trials[i] > self.limit:
            self.foods[i] = self.rng.uniform(LOW, HIGH, 2)
            self.f[i], self.v[i] = evaluate(self.foods[i])
            self.trials[i] = 0
            self.evaluations += 1
            self.scouts += 1
            self.remember_best(lam)  # the new point can be the best

    def run(self):
        for t in range(1, self.iterations + 1):
            self.step(t)
            self.record(t)
        return self.history[-1]

    def hit_iteration(self, eps=1e-4):
        # first iteration where the best is feasible and f < eps
        for h in self.history:
            if h["v"] == 0 and h["f"] < eps:
                return h["t"]
        return None
