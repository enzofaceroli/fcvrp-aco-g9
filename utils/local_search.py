import numpy as np
from numba import njit


def family_starts(n_l):
    return np.concatenate(([1], 1 + np.cumsum(n_l))).astype(np.int64)


@njit(cache=True)
def mark_used(routes, sizes, n_nodes):
    used = np.zeros(n_nodes, dtype=np.bool_)
    for r in range(routes.shape[0]):
        for k in range(sizes[r]):
            used[routes[r, k]] = True
    return used


@njit(cache=True)
def _remove(routes, sizes, r, pos):
    for k in range(pos, sizes[r] - 1):
        routes[r, k] = routes[r, k + 1]
    sizes[r] -= 1


@njit(cache=True)
def _insert(routes, sizes, r, pos, node):
    for k in range(sizes[r], pos, -1):
        routes[r, k] = routes[r, k - 1]
    routes[r, pos] = node
    sizes[r] += 1


@njit(cache=True)
def relocate(routes, sizes, loads, c, demand, Q):
    K = routes.shape[0]
    improved = False
    for a in range(K):
        i = 0
        while i < sizes[a]:
            if sizes[a] == 1:
                break
            u = routes[a, i]
            d = demand[u]
            prev_u = routes[a, i - 1] if i > 0 else 0
            next_u = routes[a, i + 1] if i + 1 < sizes[a] else 0
            gain = c[prev_u, u] + c[u, next_u] - c[prev_u, next_u]

            best_delta, mb, mj = 0, -1, -1
            for b in range(K):
                if b != a and loads[b] + d > Q:
                    continue
                for j in range(sizes[b] + 1):
                    if b == a and (j == i or j == i + 1):
                        continue
                    x = routes[b, j - 1] if j > 0 else 0
                    y = routes[b, j] if j < sizes[b] else 0
                    delta = c[x, u] + c[u, y] - c[x, y] - gain
                    if delta < best_delta:
                        best_delta, mb, mj = delta, b, j

            if mb >= 0:
                _remove(routes, sizes, a, i)
                if mb == a and mj > i:
                    mj -= 1
                _insert(routes, sizes, mb, mj, u)
                loads[a] -= d
                loads[mb] += d
                improved = True
            else:
                i += 1
    return improved


@njit(cache=True)
def swap(routes, sizes, loads, c, demand, Q):
    K = routes.shape[0]
    improved = False
    for a in range(K):
        for i in range(sizes[a]):
            for b in range(a, K):
                start_j = i + 1 if b == a else 0
                for j in range(start_j, sizes[b]):
                    u = routes[a, i]
                    v = routes[b, j]
                    diff = demand[v] - demand[u]
                    if a != b and (loads[a] + diff > Q or loads[b] - diff > Q):
                        continue

                    prev_u = routes[a, i - 1] if i > 0 else 0
                    next_v = routes[b, j + 1] if j + 1 < sizes[b] else 0
                    if a == b and j == i + 1:
                        delta = c[prev_u, v] + c[v, u] + c[u, next_v] - c[prev_u, u] - c[u, v] - c[v, next_v]
                    else:
                        next_u = routes[a, i + 1] if i + 1 < sizes[a] else 0
                        prev_v = routes[b, j - 1] if j > 0 else 0
                        delta = (
                            c[prev_u, v] + c[v, next_u] - c[prev_u, u] - c[u, next_u]
                            + c[prev_v, u] + c[u, next_v] - c[prev_v, v] - c[v, next_v]
                        )

                    if delta < 0:
                        routes[a, i] = v
                        routes[b, j] = u
                        if a != b:
                            loads[a] += diff
                            loads[b] -= diff
                        improved = True
    return improved


@njit(cache=True)
def two_opt(routes, sizes, c):
    improved = False
    for r in range(routes.shape[0]):
        found = True
        while found:
            found = False
            for i in range(sizes[r] - 1):
                prev_i = routes[r, i - 1] if i > 0 else 0
                forward = 0
                backward = 0
                for j in range(i + 1, sizes[r]):
                    forward += c[routes[r, j - 1], routes[r, j]]
                    backward += c[routes[r, j], routes[r, j - 1]]
                    next_j = routes[r, j + 1] if j + 1 < sizes[r] else 0
                    delta = c[prev_i, routes[r, j]] + c[routes[r, i], next_j] - c[prev_i, routes[r, i]] - c[routes[r, j], next_j] + backward - forward
                    if delta < 0:
                        x, y = i, j
                        while x < y:
                            routes[r, x], routes[r, y] = routes[r, y], routes[r, x]
                            x += 1
                            y -= 1
                        found = True
                        improved = True
                        break
                if found:
                    break
    return improved


@njit(cache=True)
def two_opt_star(routes, sizes, loads, c, demand, Q):
    K, V = routes.shape
    improved = False
    tail_a = np.empty(V, dtype=np.int32)
    tail_b = np.empty(V, dtype=np.int32)

    for a in range(K - 1):
        for b in range(a + 1, K):
            found = True
            while found:
                found = False
                na, nb = sizes[a], sizes[b]
                load_prefix_a = 0
                for i in range(na + 1):
                    if i > 0:
                        load_prefix_a += demand[routes[a, i - 1]]
                    x1 = routes[a, i - 1] if i > 0 else 0
                    y1 = routes[a, i] if i < na else 0
                    load_prefix_b = 0
                    for j in range(nb + 1):
                        if j > 0:
                            load_prefix_b += demand[routes[b, j - 1]]
                        if i + (nb - j) == 0 or j + (na - i) == 0:
                            continue
                        new_load_a = load_prefix_a + loads[b] - load_prefix_b
                        new_load_b = load_prefix_b + loads[a] - load_prefix_a
                        if new_load_a > Q or new_load_b > Q:
                            continue

                        x2 = routes[b, j - 1] if j > 0 else 0
                        y2 = routes[b, j] if j < nb else 0
                        delta = c[x1, y2] + c[x2, y1] - c[x1, y1] - c[x2, y2]
                        if delta < 0:
                            ca = na - i
                            cb = nb - j
                            for k in range(ca):
                                tail_a[k] = routes[a, i + k]
                            for k in range(cb):
                                tail_b[k] = routes[b, j + k]
                            for k in range(cb):
                                routes[a, i + k] = tail_b[k]
                            for k in range(ca):
                                routes[b, j + k] = tail_a[k]
                            sizes[a] = i + cb
                            sizes[b] = j + ca
                            loads[a] = new_load_a
                            loads[b] = new_load_b
                            found = True
                            improved = True
                            break
                    if found:
                        break
    return improved


@njit(cache=True)
def in_out(routes, sizes, loads, used, c, family, demand, Q, fam_starts):
    K = routes.shape[0]
    improved = False
    for a in range(K):
        i = 0
        while i < sizes[a]:
            u = routes[a, i]
            f = family[u]
            d = demand[u]
            prev_u = routes[a, i - 1] if i > 0 else 0
            next_u = routes[a, i + 1] if i + 1 < sizes[a] else 0
            gain = c[prev_u, u] + c[u, next_u] - c[prev_u, next_u]

            best_delta, mw, mb, mj = 0, -1, -1, -1
            for w in range(fam_starts[f], fam_starts[f + 1]):
                if used[w]:
                    continue
                delta = c[prev_u, w] + c[w, next_u] - c[prev_u, u] - c[u, next_u]
                if delta < best_delta:
                    best_delta, mw, mb, mj = delta, w, a, -1

                if sizes[a] == 1:
                    continue

                for b in range(K):
                    if b != a and loads[b] + d > Q:
                        continue
                    for j in range(sizes[b] + 1):
                        if b == a and (j == i or j == i + 1):
                            continue
                        x = routes[b, j - 1] if j > 0 else 0
                        y = routes[b, j] if j < sizes[b] else 0
                        delta = c[x, w] + c[w, y] - c[x, y] - gain
                        if delta < best_delta:
                            best_delta, mw, mb, mj = delta, w, b, j

            if mw >= 0:
                if mj < 0:
                    routes[a, i] = mw
                else:
                    _remove(routes, sizes, a, i)
                    if mb == a and mj > i:
                        mj -= 1
                    _insert(routes, sizes, mb, mj, mw)
                    loads[a] -= d
                    loads[mb] += d
                used[u] = False
                used[mw] = True
                improved = True
            else:
                i += 1
    return improved


@njit(cache=True)
def local_search(routes, sizes, loads, c, family, demand, Q, fam_starts):
    used = mark_used(routes, sizes, c.shape[0])
    improved = True
    while improved:
        improved = relocate(routes, sizes, loads, c, demand, Q)
        improved |= swap(routes, sizes, loads, c, demand, Q)
        improved |= two_opt(routes, sizes, c)
        improved |= two_opt_star(routes, sizes, loads, c, demand, Q)
        improved |= in_out(routes, sizes, loads, used, c, family, demand, Q, fam_starts)