"""Pure python scoring and treeshap for an exported lightgbm model.

lightgbm itself needs openmp installed on the machine (brew install libomp on a
mac, usually missing on serverless hosts), so at runtime we walk the trees
ourselves. tests/test_trees.py checks this against lightgbm's own numbers.
"""
import json
import math

import numpy as np


def load_trees(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _go_left(node, x):
    v = x[node["f"]]
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return node["nan_left"]
    return v <= node["t"]


def raw_score(trees, x):
    total = 0.0
    for tree in trees:
        node = tree
        while "v" not in node:
            node = node["l"] if _go_left(node, x) else node["r"]
        total += node["v"]
    return total


class Forest:
    """The same trees as flat numpy arrays, to score many rows at once. Walking a csv of
    100k rows node by node in python takes minutes, this takes seconds."""

    def __init__(self, trees):
        cols = [[], [], [], [], [], []]
        self.roots = []
        for tree in trees:
            self.roots.append(len(cols[0]))
            self._flatten(tree, cols)
        self.feature = np.array(cols[0], dtype=np.int64)
        self.cut = np.array(cols[1], dtype=float)
        self.nan_left = np.array(cols[2], dtype=bool)
        self.left = np.array(cols[3], dtype=np.int64)
        self.right = np.array(cols[4], dtype=np.int64)
        self.value = np.array(cols[5], dtype=float)
        self.roots = np.array(self.roots, dtype=np.int64)

    @staticmethod
    def _flatten(tree, cols):
        """Appends the nodes of one tree, children pointing at positions in the shared arrays."""
        base = len(cols[0])
        nodes = [tree]
        i = 0
        while i < len(nodes):
            n = nodes[i]
            if "v" not in n:
                nodes += [n["l"], n["r"]]
            i += 1
        index = {id(n): base + i for i, n in enumerate(nodes)}
        for n in nodes:
            leaf = "v" in n
            cols[0].append(-1 if leaf else n["f"])
            cols[1].append(0.0 if leaf else n["t"])
            cols[2].append(False if leaf else n["nan_left"])
            cols[3].append(0 if leaf else index[id(n["l"])])
            cols[4].append(0 if leaf else index[id(n["r"])])
            cols[5].append(n["v"] if leaf else 0.0)

    def raw_scores(self, x, chunk=2000):
        x = np.asarray(x, dtype=float)
        out = np.zeros(len(x))
        width = x.shape[1]
        for start in range(0, len(x), chunk):
            part = x[start:start + chunk].ravel()
            n = len(part) // width
            # one (tree, row) pair per entry, dropped once it reaches a leaf
            at = np.repeat(self.roots, n)
            row = np.tile(np.arange(n), len(self.roots))
            total = np.zeros(n)
            while len(at):
                f = self.feature[at]
                leaf = f < 0
                if leaf.any():
                    total += np.bincount(row[leaf], weights=self.value[at[leaf]], minlength=n)
                    keep = ~leaf
                    at, row, f = at[keep], row[keep], f[keep]
                v = part[row * width + f]
                go_left = np.where(np.isnan(v), self.nan_left[at], v <= self.cut[at])
                at = np.where(go_left, self.left[at], self.right[at])
            out[start:start + n] = total
        return out


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


def _count(node):
    return node["n"]


def _extend(path, zero_frac, one_frac, feature):
    path.append([feature, zero_frac, one_frac, 1.0 if not path else 0.0])
    depth = len(path) - 1
    for i in range(depth - 1, -1, -1):
        path[i + 1][3] += one_frac * path[i][3] * (i + 1) / (depth + 1)
        path[i][3] = zero_frac * path[i][3] * (depth - i) / (depth + 1)


def _unwind(path, i):
    depth = len(path) - 1
    one, zero = path[i][2], path[i][1]
    keep = path[depth][3]
    for j in range(depth - 1, -1, -1):
        if one != 0:
            hold = path[j][3]
            path[j][3] = keep * (depth + 1) / ((j + 1) * one)
            keep = hold - path[j][3] * zero * (depth - j) / (depth + 1)
        else:
            path[j][3] = path[j][3] * (depth + 1) / (zero * (depth - j))
    for j in range(i, depth):
        path[j][0], path[j][1], path[j][2] = path[j + 1][0], path[j + 1][1], path[j + 1][2]
    path.pop()


def _unwound_sum(path, i):
    depth = len(path) - 1
    one, zero = path[i][2], path[i][1]
    keep = path[depth][3]
    total = 0.0
    for j in range(depth - 1, -1, -1):
        if one != 0:
            part = keep * (depth + 1) / ((j + 1) * one)
            total += part
            keep = path[j][3] - part * zero * (depth - j) / (depth + 1)
        else:
            total += path[j][3] / (zero * (depth - j) / (depth + 1))
    return total


def _shap_walk(node, x, phi, path, zero_frac, one_frac, feature):
    path = [p[:] for p in path]
    _extend(path, zero_frac, one_frac, feature)

    if "v" in node:
        for i in range(1, len(path)):
            phi[path[i][0]] += _unwound_sum(path, i) * (path[i][2] - path[i][1]) * node["v"]
        return

    hot, cold = (node["l"], node["r"]) if _go_left(node, x) else (node["r"], node["l"])
    total = _count(node)
    seen_zero, seen_one = 1.0, 1.0

    # same feature further up this path: undo it before splitting again
    for i in range(1, len(path)):
        if path[i][0] == node["f"]:
            seen_zero, seen_one = path[i][1], path[i][2]
            _unwind(path, i)
            break

    _shap_walk(hot, x, phi, path, seen_zero * _count(hot) / total, seen_one, node["f"])
    _shap_walk(cold, x, phi, path, seen_zero * _count(cold) / total, 0.0, node["f"])


def contributions(trees, x, width):
    """Per feature contribution to the raw score, for one row."""
    phi = [0.0] * width
    for tree in trees:
        if "v" not in tree:
            _shap_walk(tree, x, phi, [], 1.0, 1.0, -1)
    return phi
