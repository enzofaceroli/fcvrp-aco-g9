import time
import numpy as np
from numba import njit

from utils.local_search import family_starts, local_search
from utils.solver import build_ant, build_greedy, evaluate, feasible_patterns


@njit(cache=True)
def set_seed(seed):
    np.random.seed(seed)


@njit(cache=True)
def deposit_pheromone(tau, routes, sizes, amount, symmetric):
    for r in range(routes.shape[0]):
        prev = 0
        for k in range(sizes[r] + 1):
            curr = routes[r, k] if k < sizes[r] else 0
            tau[prev, curr] += amount
            if symmetric:
                tau[curr, prev] += amount
            prev = curr


def run_aco(
    c,
    family,
    demand,
    n_l,
    v_l,
    d_l,
    Q,
    K,
    seed=1,
    time_limit=10.0,
    alpha=2.0,
    beta=5.0,
    rho=0.3,
    n_ants=10,
    gb_every=10,
    restart_limit=200,
):
    start = time.perf_counter()
    set_seed(seed)

    fam_starts = family_starts(n_l)
    patterns, family_type = feasible_patterns(v_l, d_l, Q, K)
    visibility = (1.0 / np.maximum(c.astype(np.float64), 0.5)) ** beta
    symmetric = bool(np.array_equal(c, c.T))
    n_arcs = int(v_l.sum()) + K

    best_routes, best_sizes, best_loads = build_greedy(c, family, demand, v_l, d_l, Q, K)
    local_search(best_routes, best_sizes, best_loads, c, family, demand, Q, fam_starts)
    best_cost = int(evaluate(best_routes, best_sizes, c))

    tau_max = 1.0 / (rho * max(best_cost, 1))
    tau = np.full(c.shape, tau_max, dtype=np.float64)

    iterations = 0
    stagnation = 0

    while time.perf_counter() - start < time_limit:
        iterations += 1
        choice = (tau if alpha == 1.0 else tau ** alpha) * visibility

        iter_routes = None
        iter_sizes = None
        iter_cost = 1 << 60
        improved = False

        for _ in range(n_ants):
            routes, sizes, loads = build_ant(choice, family, demand, v_l, d_l, Q, K, patterns, family_type)
            local_search(routes, sizes, loads, c, family, demand, Q, fam_starts)
            cost = int(evaluate(routes, sizes, c))

            if cost < iter_cost:
                iter_cost = cost
                iter_routes = routes
                iter_sizes = sizes

            if cost < best_cost:
                best_cost = cost
                best_routes = routes.copy()
                best_sizes = sizes.copy()
                best_loads = loads.copy()
                improved = True

            if time.perf_counter() - start >= time_limit:
                break

        dep_routes, dep_sizes, dep_cost = (
            (best_routes, best_sizes, best_cost)
            if iterations % gb_every == 0
            else (iter_routes, iter_sizes, iter_cost)
        )

        tau_max = 1.0 / (rho * max(best_cost, 1))
        tau_min = tau_max / (2.0 * n_arcs)
        tau *= 1.0 - rho
        deposit_pheromone(tau, dep_routes, dep_sizes, 1.0 / max(dep_cost, 1), symmetric)
        np.clip(tau, tau_min, tau_max, out=tau)

        stagnation = 0 if improved else stagnation + 1
        if stagnation >= restart_limit:
            tau.fill(tau_max)
            stagnation = 0

    elapsed = time.perf_counter() - start
    return best_routes, best_sizes, best_cost, iterations, elapsed