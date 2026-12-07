import numpy as np
from numba import njit


@njit(cache=True)
def evaluate(routes, sizes, c):
    cost = 0
    for r in range(routes.shape[0]):
        prev = 0
        for k in range(sizes[r]):
            cost += c[prev, routes[r, k]]
            prev = routes[r, k]
        if sizes[r] > 0:
            cost += c[prev, 0]
    return cost


def is_valid(routes, sizes, n, L, v_l, family, demand, Q, K):
    if routes.shape[0] != K or np.any(sizes == 0):
        return False
    visited = [int(routes[r, k]) for r in range(K) for k in range(sizes[r])]
    if len(visited) != len(set(visited)) or any(x < 1 or x > n for x in visited):
        return False
    if not np.array_equal(np.bincount(family[visited], minlength=L), v_l):
        return False
    return all(int(demand[routes[r, :sizes[r]]].sum()) <= Q for r in range(K))


@njit(cache=True)
def roulette(weights, count):
    total = 0.0
    for k in range(count):
        total += weights[k]
    if total <= 0.0:
        return np.random.randint(count)
    target = np.random.random() * total
    acc = 0.0
    for k in range(count):
        acc += weights[k]
        if acc >= target:
            return k
    return count - 1


def demand_types(d_l):
    values = np.unique(d_l)[::-1].copy()
    family_type = np.array([int(np.where(values == d)[0][0]) for d in d_l], dtype=np.int64)
    return values, family_type


def feasible_patterns(v_l, d_l, Q, K, max_patterns=8, seed=0, node_limit=200000, restarts=40):
    values, family_type = demand_types(d_l)
    D = len(values)
    stock = np.bincount(family_type, weights=v_l, minlength=D).astype(int).tolist()
    sizes = [int(x) for x in values]
    rng = np.random.default_rng(seed)
    found = {}

    for attempt in range(restarts):
        if len(found) >= max_patterns:
            break
        nodes = [0]
        failed = set()
        rem = list(stock)
        pattern = []

        def vehicle(k, total, items):
            if k == K:
                return total == 0
            open_after = K - k - 1
            state = (k, tuple(rem))
            if state in failed or items < K - k:
                return False
            largest = next(t for t in range(D) if rem[t])
            minimum = total - open_after * Q
            load = [0] * D
            load[largest] = 1
            rem[largest] -= 1

            def fill(t, current_sum, n_items):
                nodes[0] += 1
                if nodes[0] > node_limit:
                    raise TimeoutError
                if t == D:
                    if current_sum < minimum or items - n_items < open_after:
                        return False
                    pattern.append(list(load))
                    if vehicle(k + 1, total - current_sum, items - n_items):
                        return True
                    pattern.pop()
                    return False
                max_q = min(rem[t], (Q - current_sum) // sizes[t])
                options = list(range(max_q, -1, -1))
                if attempt and max_q and rng.random() < 0.3:
                    rng.shuffle(options)
                for q in options:
                    rem[t] -= q
                    load[t] += q
                    ok = fill(t + 1, current_sum + q * sizes[t], n_items + q)
                    rem[t] += q
                    load[t] -= q
                    if ok:
                        return True
                return False

            ok = fill(largest, sizes[largest], 1)
            rem[largest] += 1
            if not ok:
                failed.add(state)
            return ok

        try:
            total = sum(q * t for q, t in zip(stock, sizes))
            if vehicle(0, total, sum(stock)):
                found[tuple(sorted(map(tuple, pattern)))] = np.array(pattern, dtype=np.int64)
        except TimeoutError:
            pass

    if not found:
        return np.zeros((0, K, D), dtype=np.int64), family_type
    return np.stack(list(found.values())), family_type


@njit(cache=True)
def distribute_pattern(pattern, family_type, v_l):
    K, D = pattern.shape
    L = v_l.shape[0]
    counts_rf = np.zeros((K, L), dtype=np.int64)
    order = np.random.permutation(K)
    items = np.empty(v_l.sum(), dtype=np.int64)
    for t in range(D):
        m = 0
        for f in range(L):
            if family_type[f] == t:
                for _ in range(v_l[f]):
                    items[m] = f
                    m += 1
        slots = items[:m].copy()
        np.random.shuffle(slots)
        idx = 0
        for r in range(K):
            for _ in range(pattern[r, t]):
                counts_rf[order[r], slots[idx]] += 1
                idx += 1
    return counts_rf


@njit(cache=True)
def pack_bins(v_l, d_l, Q, K, best_fit):
    L = v_l.shape[0]
    V = int(v_l.sum())
    items = np.empty(V, dtype=np.int64)
    idx = 0
    for f in range(L):
        for _ in range(v_l[f]):
            items[idx] = f
            idx += 1
    np.random.shuffle(items)

    keys = np.empty(V)
    for idx in range(V):
        keys[idx] = -d_l[items[idx]]
    items = items[np.argsort(keys, kind="mergesort")]

    counts = np.zeros((K, L), dtype=np.int64)
    loads = np.zeros(K, dtype=np.int64)
    item_counts = np.zeros(K, dtype=np.int64)
    ok = True

    for idx in range(V):
        f = items[idx]
        d = d_l[f]
        chosen = -1
        for r in range(K):
            if loads[r] + d <= Q:
                if chosen < 0:
                    chosen = r
                elif best_fit and loads[r] > loads[chosen]:
                    chosen = r
                elif not best_fit and loads[r] < loads[chosen]:
                    chosen = r
        if chosen < 0:
            ok = False
            chosen = int(np.argmin(loads))
        counts[chosen, f] += 1
        loads[chosen] += d
        item_counts[chosen] += 1

    for r in range(K):
        if item_counts[r] == 0:
            donor = int(np.argmax(item_counts))
            smallest = -1
            for f in range(L):
                if counts[donor, f] > 0 and (smallest < 0 or d_l[f] < d_l[smallest]):
                    smallest = f
            counts[donor, smallest] -= 1
            counts[r, smallest] += 1
            loads[donor] -= d_l[smallest]
            loads[r] += d_l[smallest]
            item_counts[donor] -= 1
            item_counts[r] += 1

    return counts, ok


@njit(cache=True)
def build_packed(choice, family, demand, v_l, d_l, Q, K, patterns, family_type, attempts=20):
    n = family.shape[0] - 1
    V = int(v_l.sum())
    counts_rf, ok = pack_bins(v_l, d_l, Q, K, False)
    t = 0
    while not ok and t < attempts:
        counts_rf, ok = pack_bins(v_l, d_l, Q, K, True)
        t += 1
    if not ok and patterns.shape[0] > 0:
        counts_rf = distribute_pattern(patterns[np.random.randint(patterns.shape[0])], family_type, v_l)

    routes = np.zeros((K, V), dtype=np.int32)
    sizes = np.zeros(K, dtype=np.int32)
    loads = np.zeros(K, dtype=np.int64)
    used = np.zeros(n + 1, dtype=np.bool_)
    weights = np.empty(n + 1)
    candidates = np.empty(n + 1, dtype=np.int64)

    for r in range(K):
        quota = counts_rf[r].copy()
        curr = 0
        for _ in range(quota.sum()):
            q = 0
            for j in range(1, n + 1):
                if not used[j] and quota[family[j]] > 0:
                    candidates[q] = j
                    weights[q] = choice[curr, j]
                    q += 1
            j = candidates[roulette(weights, q)]
            routes[r, sizes[r]] = j
            sizes[r] += 1
            loads[r] += demand[j]
            used[j] = True
            quota[family[j]] -= 1
            curr = j

    return routes, sizes, loads


@njit(cache=True)
def greedy_step(c, family, demand, v_l, Q, K):
    n = family.shape[0] - 1
    V = int(v_l.sum())
    routes = np.zeros((K, V), dtype=np.int32)
    sizes = np.zeros(K, dtype=np.int32)
    loads = np.zeros(K, dtype=np.int64)
    quota = v_l.copy()
    used = np.zeros(n + 1, dtype=np.bool_)

    for step in range(V):
        best = 1 << 60
        mj, mr, mp = -1, -1, -1
        for j in range(1, n + 1):
            if used[j] or quota[family[j]] == 0:
                continue
            for r in range(K):
                if step < K and sizes[r] > 0:
                    continue
                if loads[r] + demand[j] > Q:
                    continue
                for p in range(sizes[r] + 1):
                    a = routes[r, p - 1] if p > 0 else 0
                    b = routes[r, p] if p < sizes[r] else 0
                    delta = c[a, j] + c[j, b] - (c[a, b] if sizes[r] > 0 else 0)
                    if delta < best:
                        best, mj, mr, mp = delta, j, r, p

        if mj < 0:
            return routes, sizes, loads, False

        for k in range(sizes[mr], mp, -1):
            routes[mr, k] = routes[mr, k - 1]
        routes[mr, mp] = mj
        sizes[mr] += 1
        loads[mr] += demand[mj]
        used[mj] = True
        quota[family[mj]] -= 1

    return routes, sizes, loads, True


def build_greedy(c, family, demand, v_l, d_l, Q, K):
    routes, sizes, loads, ok = greedy_step(c, family, demand, v_l, Q, K)
    if ok:
        return routes, sizes, loads
    patterns, family_type = feasible_patterns(v_l, d_l, Q, K)
    choice = (1.0 / np.maximum(c.astype(np.float64), 0.5)) ** 8
    return build_packed(choice, family, demand, v_l, d_l, Q, K, patterns, family_type)

@njit(cache=True)
def build_sequential(choice, family, demand, v_l, d_l, Q, K):
    n = family.shape[0] - 1
    V = int(v_l.sum())
    routes = np.zeros((K, V), dtype=np.int32)
    sizes = np.zeros(K, dtype=np.int32)
    loads = np.zeros(K, dtype=np.int64)
    quota = v_l.copy()
    used = np.zeros(n + 1, dtype=np.bool_)
    weights = np.empty(n + 1)
    candidates = np.empty(n + 1, dtype=np.int64)

    remaining = V
    remaining_demand = int((v_l * d_l).sum())
    r = 0
    curr = 0

    while remaining > 0:
        routes_left = K - r - 1
        if sizes[r] > 0 and routes_left > 0 and remaining <= routes_left:
            r += 1
            curr = 0
            continue

        count = 0
        for j in range(1, n + 1):
            if not used[j] and quota[family[j]] > 0 and loads[r] + demand[j] <= Q:
                candidates[count] = j
                weights[count] = choice[curr, j]
                count += 1

        if count == 0:
            if routes_left == 0 or sizes[r] == 0:
                return routes, sizes, loads, False
            r += 1
            curr = 0
            continue

        if sizes[r] > 0 and routes_left > 0 and remaining_demand <= routes_left * Q and remaining >= routes_left:
            candidates[count] = 0
            weights[count] = choice[curr, 0]
            count += 1

        j = candidates[roulette(weights, count)]
        if j == 0:
            r += 1
            curr = 0
            continue

        routes[r, sizes[r]] = j
        sizes[r] += 1
        loads[r] += demand[j]
        used[j] = True
        quota[family[j]] -= 1
        remaining -= 1
        remaining_demand -= demand[j]
        curr = j

    return routes, sizes, loads, r == K - 1


@njit(cache=True)
def build_ant(choice, family, demand, v_l, d_l, Q, K, patterns, family_type):
    routes, sizes, loads, ok = build_sequential(choice, family, demand, v_l, d_l, Q, K)
    if ok:
        return routes, sizes, loads
    return build_packed(choice, family, demand, v_l, d_l, Q, K, patterns, family_type, attempts=5)