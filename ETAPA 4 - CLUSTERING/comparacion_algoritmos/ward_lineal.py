"""Ward exacto sobre vectores: cadenas de vecinos reciprocos, memoria O(n*p)."""
import numpy as np
from scipy.spatial.distance import cdist


def ward_vectorial(X):
    centers = np.array(X, dtype=float, order="C", copy=True)
    n = len(centers)
    if n < 2:
        raise ValueError("Se necesitan al menos dos observaciones.")
    weights = np.ones(n)
    active = np.ones(n, dtype=bool)
    nodes = np.arange(n)
    chain = []
    merges = []
    for step in range(n - 1):
        if not chain:
            chain.append(int(np.flatnonzero(active)[0]))
        while True:
            a = chain[-1]
            ids = np.flatnonzero(active)
            ds = cdist(centers[a:a + 1], centers[ids], metric="sqeuclidean")[0]
            ds *= weights[ids] / (weights[a] + weights[ids]) * (2 * weights[a])
            ds[np.searchsorted(ids, a)] = np.inf
            i = int(np.argmin(ds))
            # Preferir el anterior en empates evita ciclos de mas de dos nodos.
            if len(chain) > 1:
                prev = np.searchsorted(ids, chain[-2])
                if ds[prev] <= ds[i]:
                    i = prev
            b = int(ids[i])
            if len(chain) >= 2 and b == chain[-2]:
                del chain[-2:]
                break
            chain.append(b)
        weight = weights[a] + weights[b]
        merges.append((nodes[a], nodes[b], np.sqrt(ds[i]), weight))
        centers[a] += (centers[b] - centers[a]) * (weights[b] / weight)
        weights[a] = weight
        nodes[a] = n + step
        active[b] = False

    # Las fusiones independientes se pueden descubrir fuera de orden.
    order = np.argsort([m[2] for m in merges], kind="stable")
    renumber = np.arange(2 * n - 1)
    Z = np.empty((n - 1, 4))
    for i, source in enumerate(order):
        a, b, height, size = merges[source]
        renumber[n + source] = n + i
        left, right = sorted([renumber[a], renumber[b]])
        if right >= n + i:
            raise ArithmeticError("Altura de fusion no monotona; no exportar arbol.")
        Z[i] = (left, right, height, size)
    return Z
