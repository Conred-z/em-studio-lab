"""Explicit NumPy implementations for the classic-algorithm teaching pages."""
from __future__ import annotations

import itertools
import math
import time
from collections import Counter, defaultdict

import numpy as np


class ClassicError(ValueError):
    """A user-correctable experiment input error."""


def _number(config: dict, name: str, default: float, low: float, high: float) -> float:
    try:
        value = float(config.get(name, default))
    except (TypeError, ValueError) as exc:
        raise ClassicError(f"参数 {name} 不是有效数值。") from exc
    if not math.isfinite(value) or not low <= value <= high:
        raise ClassicError(f"参数 {name} 应在 {low}–{high} 之间。")
    return value


def _integer(config: dict, name: str, default: int, low: int, high: int) -> int:
    return int(round(_number(config, name, default, low, high)))


def _choice(config: dict, name: str, default: str, allowed: tuple[str, ...]) -> str:
    value = str(config.get(name, default))
    if value not in allowed:
        raise ClassicError(f"参数 {name} 仅支持：{'、'.join(allowed)}。")
    return value


def _transform(X: np.ndarray, method: str):
    if method == "zscore":
        offset = X.mean(axis=0)
        scale = X.std(axis=0)
    elif method == "minmax":
        offset = X.min(axis=0)
        scale = X.max(axis=0) - offset
    elif method == "none":
        offset = np.zeros(X.shape[1])
        scale = np.ones(X.shape[1])
    else:
        raise ClassicError("预处理仅支持 none、zscore 或 minmax。")
    scale = np.where(scale < 1e-12, 1.0, scale)
    return (X - offset) / scale, offset, scale


def _distance(X: np.ndarray, Y: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    if metric == "manhattan":
        return np.abs(X[:, None, :] - Y[None, :, :]).sum(axis=2)
    if metric != "euclidean":
        raise ClassicError("距离度量仅支持 euclidean 或 manhattan。")
    return np.sqrt(np.maximum(((X[:, None, :] - Y[None, :, :]) ** 2).sum(axis=2), 0))


def _split(y: np.ndarray, ratio: float, seed: int):
    rng = np.random.default_rng(seed)
    test = np.zeros(len(y), dtype=bool)
    for label in np.unique(y):
        indices = np.flatnonzero(y == label)
        rng.shuffle(indices)
        count = max(1, int(round(len(indices) * ratio)))
        if len(indices) > 1:
            count = min(count, len(indices) - 1)
        test[indices[:count]] = True
    if not test.any() or test.all():
        raise ClassicError("训练集／测试集划分失败，请调整测试集比例。")
    return test


def _confusion(truth: np.ndarray, predicted: np.ndarray):
    size = int(max(truth.max(initial=0), predicted.max(initial=0))) + 1
    matrix = np.zeros((size, size), dtype=int)
    for actual, guess in zip(truth, predicted):
        matrix[int(actual), int(guess)] += 1
    return matrix.tolist()


def _boundary(predict, raw_X: np.ndarray, offset: np.ndarray, scale: np.ndarray, steps: int = 30):
    if raw_X.shape[1] != 2:
        return None
    x_min, x_max = raw_X[:, 0].min(), raw_X[:, 0].max()
    y_min, y_max = raw_X[:, 1].min(), raw_X[:, 1].max()
    x_pad = max((x_max - x_min) * 0.06, 1e-6)
    y_pad = max((y_max - y_min) * 0.06, 1e-6)
    xs = np.linspace(x_min - x_pad, x_max + x_pad, steps)
    ys = np.linspace(y_min - y_pad, y_max + y_pad, steps)
    xx, yy = np.meshgrid(xs, ys)
    raw = np.column_stack([xx.ravel(), yy.ravel()])
    labels = np.asarray(predict((raw - offset) / scale), dtype=int).reshape(len(ys), len(xs))
    return {"x": xs.tolist(), "y": ys.tolist(), "labels": labels.tolist()}


def _classification_result(raw_X, y, test, predict, metrics, started, **extra):
    predictions = np.asarray(predict, dtype=int)
    truth = y[test]
    guessed = predictions[test]
    correct = int(np.count_nonzero(truth == guessed))
    metrics.update({
        "accuracy": float(correct / len(truth)),
        "train_accuracy": float(np.mean(predictions[~test] == y[~test])),
        "correct_count": correct,
        "incorrect_count": int(len(truth) - correct),
        "runtime_ms": round((time.perf_counter() - started) * 1000, 2),
    })
    return {
        "kind": "classification", "points": raw_X.tolist(), "true_labels": y.tolist(),
        "labels": predictions.tolist(), "test_mask": test.tolist(), "confusion": _confusion(truth, guessed),
        "metrics": metrics, **extra,
    }


def _silhouette(D: np.ndarray, labels: np.ndarray):
    valid = labels >= 0
    unique = np.unique(labels[valid])
    if len(unique) < 2 or valid.sum() < 3:
        return None
    scores = []
    for i in np.flatnonzero(valid):
        same = valid & (labels == labels[i])
        same[i] = False
        a = D[i, same].mean() if same.any() else 0.0
        b = min(D[i, valid & (labels == label)].mean() for label in unique if label != labels[i])
        scores.append((b - a) / max(a, b, 1e-12) if same.any() else 0.0)
    return float(np.mean(scores))


def _clustering_result(raw_X, y, labels, D, metrics, started, **extra):
    metrics.update({
        "clusters": int(len(np.unique(labels[labels >= 0]))),
        "silhouette": _silhouette(D, labels),
        "runtime_ms": round((time.perf_counter() - started) * 1000, 2),
    })
    return {
        "kind": "clustering", "points": raw_X.tolist(),
        "true_labels": None if y is None else y.tolist(), "labels": labels.tolist(),
        "metrics": metrics, **extra,
    }


class _TreeBuilder:
    def __init__(self, X, y, variant, max_depth, min_samples, max_thresholds):
        self.X, self.y = X, y
        self.variant = variant
        self.max_depth = max_depth
        self.min_samples = min_samples
        self.max_thresholds = max_thresholds
        self.class_count = int(y.max()) + 1

    def _impurity(self, indices):
        counts = np.bincount(self.y[indices], minlength=self.class_count)
        p = counts[counts > 0] / len(indices)
        if self.variant == "cart":
            return float(1 - np.sum(p * p))
        return float(-np.sum(p * np.log2(p)))

    def _leaf(self, indices, depth):
        counts = np.bincount(self.y[indices], minlength=self.class_count)
        return {
            "leaf": True, "samples": int(len(indices)), "prediction": int(counts.argmax()),
            "distribution": counts.tolist(), "impurity": self._impurity(indices), "depth": depth,
        }

    def build(self, indices=None, depth=0):
        if indices is None:
            indices = np.arange(len(self.y))
        if depth >= self.max_depth or len(indices) < self.min_samples * 2 or len(np.unique(self.y[indices])) == 1:
            return self._leaf(indices, depth)
        parent = self._impurity(indices)
        best = None
        for feature in range(self.X.shape[1]):
            values = self.X[indices, feature]
            if np.ptp(values) < 1e-12:
                continue
            quantiles = np.linspace(0, 1, min(self.max_thresholds + 2, len(np.unique(values)) + 1))[1:-1]
            thresholds = np.unique(np.quantile(values, quantiles))
            for threshold in thresholds:
                left_mask = values <= threshold
                left_count = int(left_mask.sum())
                right_count = len(indices) - left_count
                if left_count < self.min_samples or right_count < self.min_samples:
                    continue
                left_idx, right_idx = indices[left_mask], indices[~left_mask]
                gain = parent - (left_count * self._impurity(left_idx) + right_count * self._impurity(right_idx)) / len(indices)
                score = gain
                if self.variant == "c45":
                    split_info = 0.0
                    for count in (left_count, right_count):
                        p = count / len(indices)
                        split_info -= p * math.log2(p)
                    score = gain / split_info if split_info > 1e-12 else 0.0
                if gain > 1e-10 and (best is None or score > best[0]):
                    best = (score, gain, feature, float(threshold), left_idx, right_idx)
        if best is None:
            return self._leaf(indices, depth)
        _, gain, feature, threshold, left_idx, right_idx = best
        return {
            "leaf": False, "samples": int(len(indices)), "prediction": int(np.bincount(self.y[indices], minlength=self.class_count).argmax()),
            "distribution": np.bincount(self.y[indices], minlength=self.class_count).tolist(),
            "impurity": parent, "depth": depth, "feature": feature, "threshold": threshold, "gain": gain,
            "left": self.build(left_idx, depth + 1), "right": self.build(right_idx, depth + 1),
        }

    @staticmethod
    def predict_tree(tree, X):
        output = []
        for row in X:
            node = tree
            while not node["leaf"]:
                node = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
            output.append(node["prediction"])
        return np.asarray(output, dtype=int)


def _run_tree(algorithm, raw_X, X, y, config, started, offset, scale):
    variant = _choice(config, "variant", "id3", ("id3", "c45")) if algorithm == "tree" else "cart"
    builder = _TreeBuilder(
        X, y, variant, _integer(config, "max_depth", 4, 1, 8),
        _integer(config, "min_samples", 4, 2, 20), _integer(config, "max_thresholds", 16, 6, 30),
    )
    test = _split(y, _number(config, "test_ratio", 0.25, 0.1, 0.5), _integer(config, "seed", 42, 0, 999999))
    train = ~test
    builder.X, builder.y = X[train], y[train]
    tree = builder.build()
    predict = lambda values: _TreeBuilder.predict_tree(tree, values)
    predictions = predict(X)
    leaves = 0
    max_depth = 0
    stack = [tree]
    while stack:
        node = stack.pop()
        max_depth = max(max_depth, node["depth"])
        if node["leaf"]:
            leaves += 1
        else:
            stack.extend([node["left"], node["right"]])
    return _classification_result(
        raw_X, y, test, predictions, {"variant": variant, "leaves": leaves, "depth": max_depth}, started,
        tree=tree, boundary=_boundary(predict, raw_X, offset, scale),
    )


def _run_knn(raw_X, X, y, config, started, offset, scale):
    k = _integer(config, "k", 5, 1, 25)
    metric = _choice(config, "metric", "euclidean", ("euclidean", "manhattan"))
    weighting = _choice(config, "weights", "distance", ("uniform", "distance"))
    test = _split(y, _number(config, "test_ratio", 0.25, 0.1, 0.5), _integer(config, "seed", 42, 0, 999999))
    train_X, train_y = X[~test], y[~test]
    k = min(k, len(train_X))

    def details(values):
        distances = _distance(values, train_X, metric)
        nearest = np.argsort(distances, axis=1)[:, :k]
        predictions, probabilities = [], []
        for row, indices in enumerate(nearest):
            weights = np.ones(k) if weighting == "uniform" else 1 / (distances[row, indices] + 1e-9)
            scores = np.zeros(int(y.max()) + 1)
            for index, weight in zip(indices, weights):
                scores[train_y[index]] += weight
            predictions.append(int(scores.argmax()))
            probabilities.append((scores / scores.sum()).tolist())
        return np.asarray(predictions), probabilities, nearest, distances

    predictions = details(X)[0]
    query_raw = np.asarray(config.get("query", [0.0, 0.0]), dtype=float)
    if query_raw.shape != (raw_X.shape[1],) or not np.isfinite(query_raw).all():
        raise ClassicError("查询点应包含两个有限数值坐标。")
    query = (query_raw - offset) / scale
    query_prediction, query_probability, query_indices, query_distances = details(query[None, :])
    original_indices = np.flatnonzero(~test)
    neighbors = [{
        "index": int(original_indices[index]), "distance": float(query_distances[0, index]),
        "label": int(train_y[index]), "point": raw_X[original_indices[index]].tolist(),
    } for index in query_indices[0]]
    return _classification_result(
        raw_X, y, test, predictions, {"k": k, "metric": metric}, started,
        boundary=_boundary(lambda values: details(values)[0], raw_X, offset, scale),
        query={"point": query_raw.tolist(), "prediction": int(query_prediction[0]), "probabilities": query_probability[0]},
        neighbors=neighbors,
    )


def _run_bp(raw_X, X, y, config, started, offset, scale):
    if set(np.unique(y)) != {0, 1}:
        raise ClassicError("当前 BP 教学实验需要二分类标签，请选择“重叠双峰”数据。")
    hidden = _integer(config, "hidden", 6, 2, 16)
    learning_rate = _number(config, "learning_rate", 0.1, 0.005, 0.8)
    epochs = _integer(config, "epochs", 180, 20, 500)
    l2 = _number(config, "l2", 1e-4, 0, 0.1)
    activation = _choice(config, "activation", "tanh", ("tanh", "sigmoid"))
    test = _split(y, _number(config, "test_ratio", 0.25, 0.1, 0.5), _integer(config, "seed", 42, 0, 999999))
    rng = np.random.default_rng(_integer(config, "seed", 42, 0, 999999) + 19)
    train_X, train_y = X[~test], y[~test].astype(float)
    W1 = rng.normal(0, math.sqrt(2 / (X.shape[1] + hidden)), (X.shape[1], hidden))
    b1 = np.zeros(hidden)
    W2 = rng.normal(0, math.sqrt(1 / hidden), (hidden, 1))
    b2 = np.zeros(1)

    def forward(values):
        z1 = values @ W1 + b1
        a1 = np.tanh(z1) if activation == "tanh" else 1 / (1 + np.exp(-np.clip(z1, -40, 40)))
        z2 = a1 @ W2 + b2
        probability = 1 / (1 + np.exp(-np.clip(z2, -40, 40)))
        return a1, probability[:, 0]

    history = []
    snapshot = max(1, epochs // 160)
    for epoch in range(1, epochs + 1):
        a1, probability = forward(train_X)
        target = train_y[:, None]
        dz2 = (probability[:, None] - target) / len(train_X)
        dW2 = a1.T @ dz2 + l2 * W2
        db2 = dz2.sum(axis=0)
        da1 = dz2 @ W2.T
        dz1 = da1 * (1 - a1 * a1) if activation == "tanh" else da1 * a1 * (1 - a1)
        dW1 = train_X.T @ dz1 + l2 * W1
        db1 = dz1.sum(axis=0)
        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2
        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1
        if epoch == 1 or epoch % snapshot == 0 or epoch == epochs:
            _, train_p = forward(train_X)
            _, test_p = forward(X[test])
            loss = -np.mean(train_y * np.log(np.clip(train_p, 1e-12, 1)) + (1 - train_y) * np.log(np.clip(1 - train_p, 1e-12, 1)))
            loss += 0.5 * l2 * (np.sum(W1 * W1) + np.sum(W2 * W2))
            history.append({"iteration": epoch, "loss": float(loss), "accuracy": float(np.mean((test_p >= 0.5) == y[test]))})

    predict = lambda values: (forward(values)[1] >= 0.5).astype(int)
    return _classification_result(
        raw_X, y, test, predict(X), {"epochs": epochs, "hidden": hidden, "loss": history[-1]["loss"]}, started,
        history=history, boundary=_boundary(predict, raw_X, offset, scale),
        network={"input": X.shape[1], "hidden": hidden, "output": 1, "activation": activation,
                 "parameters": int((X.shape[1] + 1) * hidden + hidden + 1)},
    )


def _run_adaboost(raw_X, X, y, config, started, offset, scale):
    if set(np.unique(y)) != {0, 1}:
        raise ClassicError("当前 AdaBoost 教学实验需要二分类标签，请选择“重叠双峰”数据。")
    rounds = _integer(config, "n_estimators", 25, 1, 80)
    learning_rate = _number(config, "learning_rate", 0.5, 0.05, 1.5)
    test = _split(y, _number(config, "test_ratio", 0.25, 0.1, 0.5), _integer(config, "seed", 42, 0, 999999))
    train_X = X[~test]
    target = y[~test] * 2 - 1
    sample_weights = np.full(len(train_X), 1 / len(train_X))
    estimators, history = [], []
    scores = np.zeros(len(X))
    train_scores = np.zeros(len(train_X))

    for round_index in range(1, rounds + 1):
        best = None
        for feature in range(X.shape[1]):
            values = train_X[:, feature]
            thresholds = np.unique(np.quantile(values, np.linspace(0.05, 0.95, 18)))
            for threshold in thresholds:
                base = np.where(values <= threshold, -1, 1)
                error = float(sample_weights[base != target].sum())
                polarity = 1
                if error > 0.5:
                    error, polarity = 1 - error, -1
                if best is None or error < best[0]:
                    best = (error, feature, float(threshold), polarity)
        if best is None or best[0] >= 0.5 - 1e-12:
            break
        error, feature, threshold, polarity = best
        alpha = learning_rate * 0.5 * math.log((1 - max(error, 1e-12)) / max(error, 1e-12))
        train_prediction = np.where(train_X[:, feature] <= threshold, -1, 1) * polarity
        sample_weights *= np.exp(-alpha * target * train_prediction)
        sample_weights /= sample_weights.sum()
        prediction = np.where(X[:, feature] <= threshold, -1, 1) * polarity
        scores += alpha * prediction
        train_scores += alpha * train_prediction
        estimators.append({"feature": feature, "threshold": threshold,
                           "raw_threshold": float(threshold * scale[feature] + offset[feature]),
                           "polarity": polarity, "alpha": alpha, "weighted_error": error})
        history.append({"iteration": round_index, "weighted_error": error,
                        "accuracy": float(np.mean(np.where(train_scores >= 0, 1, -1) == target)), "alpha": alpha})
        if error <= 1e-12:
            break
    if not estimators:
        raise ClassicError("没有找到有效弱分类器，请更换数据或调整预处理。")
    full_weights = np.zeros(len(X))
    full_weights[~test] = sample_weights
    return _classification_result(
        raw_X, y, test, (scores >= 0).astype(int), {"iterations": len(estimators)}, started,
        history=history, estimators=estimators, sample_weights=full_weights.tolist(),
        boundary=_boundary(lambda values: _ada_predict(values, estimators), raw_X, offset, scale),
    )


def _ada_predict(X, estimators):
    score = np.zeros(len(X))
    for estimator in estimators:
        score += estimator["alpha"] * np.where(X[:, estimator["feature"]] <= estimator["threshold"], -1, 1) * estimator["polarity"]
    return (score >= 0).astype(int)


def _medoid_labels(D, medoids):
    labels = D[:, medoids].argmin(axis=1)
    return labels, D[:, medoids].min(axis=1)


def _run_kmedoids(raw_X, X, y, config, started):
    variant = _choice(config, "variant", "pam", ("pam", "clarans"))
    k = _integer(config, "k", 3, 1, 8)
    if k > len(X):
        raise ClassicError("K 不能超过样本数量。")
    metric = _choice(config, "metric", "euclidean", ("euclidean", "manhattan"))
    seed = _integer(config, "seed", 42, 0, 999999)
    max_iter = _integer(config, "max_iter", 40, 1, 80)
    D = _distance(X, X, metric)
    rng = np.random.default_rng(seed)
    initial = rng.choice(len(X), k, replace=False)
    history = []

    def cost(medoids):
        return float(D[:, medoids].min(axis=1).sum())

    if variant == "pam":
        medoids = initial.copy()
        history.append({"iteration": 0, "sse": cost(medoids)})
        for iteration in range(1, max_iter + 1):
            current = cost(medoids)
            best_cost, best_swap = current, None
            non_medoids = np.setdiff1d(np.arange(len(X)), medoids)
            for position in range(k):
                for candidate in non_medoids:
                    trial = medoids.copy()
                    trial[position] = candidate
                    value = cost(trial)
                    if value < best_cost - 1e-10:
                        best_cost, best_swap = value, (position, int(candidate))
            if best_swap is None:
                break
            medoids[best_swap[0]] = best_swap[1]
            history.append({"iteration": iteration, "sse": best_cost})
    else:
        max_neighbor = _integer(config, "max_neighbor", 60, 10, 200)
        num_local = _integer(config, "num_local", 3, 1, 8)
        best_medoids, best_cost = None, math.inf
        iteration = 0
        for local in range(num_local):
            medoids = initial.copy() if local == 0 else rng.choice(len(X), k, replace=False)
            current = cost(medoids)
            for _ in range(max_neighbor):
                position = int(rng.integers(k))
                candidate = int(rng.choice(np.setdiff1d(np.arange(len(X)), medoids)))
                trial = medoids.copy()
                trial[position] = candidate
                value = cost(trial)
                if value < current - 1e-10:
                    medoids, current = trial, value
                    iteration += 1
                    history.append({"iteration": iteration, "sse": current})
            if current < best_cost:
                best_medoids, best_cost = medoids.copy(), current
        medoids = best_medoids
        history.insert(0, {"iteration": 0, "sse": cost(initial)})
    labels, nearest = _medoid_labels(D, medoids)
    return _clustering_result(
        raw_X, y, labels, D, {"variant": variant, "iterations": max(0, len(history) - 1),
                              "total_distance": float(nearest.sum()), "sse": float(np.sum(nearest ** 2))}, started,
        history=history, medoids=medoids.tolist(), centers=raw_X[medoids].tolist(),
    )


def _run_hierarchical(raw_X, X, y, config, started):
    variant = _choice(config, "variant", "agnes", ("agnes", "diana"))
    k = _integer(config, "k", 3, 1, 8)
    if k > len(X):
        raise ClassicError("目标簇数不能超过样本数量。")
    metric = _choice(config, "metric", "euclidean", ("euclidean", "manhattan"))
    linkage = _choice(config, "linkage", "average", ("single", "complete", "average"))
    D = _distance(X, X, metric)
    clusters = [np.asarray([i]) for i in range(len(X))]
    merges = []

    if variant == "agnes":
        distances = D.copy()
        node_ids = list(range(len(X)))
        for iteration in range(1, len(X) - k + 1):
            upper = distances.copy()
            upper[np.tril_indices(len(upper))] = np.inf
            a, b = np.unravel_index(np.argmin(upper), upper.shape)
            height = float(distances[a, b])
            merged = np.concatenate([clusters[a], clusters[b]])
            if linkage == "single":
                new_distances = np.minimum(distances[a], distances[b])
            elif linkage == "complete":
                new_distances = np.maximum(distances[a], distances[b])
            else:
                new_distances = (distances[a] * len(clusters[a]) + distances[b] * len(clusters[b])) / (len(clusters[a]) + len(clusters[b]))
            merges.append({"iteration": iteration, "height": height, "size": int(len(merged)),
                           "left": node_ids[a], "right": node_ids[b]})
            keep = [i for i in range(len(clusters)) if i not in (a, b)]
            distances = distances[np.ix_(keep, keep)]
            distances = np.column_stack([distances, new_distances[keep]])
            distances = np.vstack([distances, np.append(new_distances[keep], 0.0)])
            clusters = [clusters[i] for i in keep] + [merged]
            node_ids = [node_ids[i] for i in keep] + [len(X) + iteration - 1]
    else:
        # DIANA starts from the complete dataset and divisively forms k clusters.
        clusters = [np.arange(len(X))]
        for iteration in range(1, k):
            diameters = [D[np.ix_(cluster, cluster)].max() if len(cluster) > 1 else 0 for cluster in clusters]
            selected = int(np.argmax(diameters))
            cluster = clusters[selected]
            if len(cluster) < 2:
                raise ClassicError("当前数据无法继续分裂，请减少目标簇数。")
            local = D[np.ix_(cluster, cluster)]
            seed_pos = int(np.argmax(local.mean(axis=1)))
            splinter = [seed_pos]
            remainder = [i for i in range(len(cluster)) if i != seed_pos]
            while remainder:
                best_point, best_delta = None, 0.0
                for point in remainder:
                    own = local[point, remainder].sum() / max(len(remainder) - 1, 1)
                    other = local[point, splinter].mean()
                    delta = float(own - other)
                    if delta > best_delta:
                        best_point, best_delta = point, delta
                if best_point is None:
                    break
                remainder.remove(best_point)
                splinter.append(best_point)
            if not remainder:
                remainder, splinter = splinter[:-1], splinter[-1:]
            first, second = cluster[remainder], cluster[splinter]
            merges.append({"iteration": iteration, "height": float(diameters[selected]),
                           "size": int(len(cluster)), "left_size": int(len(first)), "right_size": int(len(second))})
            clusters.pop(selected)
            clusters.extend([first, second])
    labels = np.zeros(len(X), dtype=int)
    for label, cluster in enumerate(clusters):
        labels[cluster] = label
    centers = np.asarray([raw_X[labels == label].mean(axis=0) for label in range(len(clusters))])
    return _clustering_result(
        raw_X, y, labels, D, {"variant": variant, "iterations": len(merges)}, started,
        history=merges, centers=centers.tolist(), merges=merges,
    )


def _run_dbscan(raw_X, X, y, config, started):
    eps = _number(config, "eps", 0.45, 0.02, 3)
    min_samples = _integer(config, "min_samples", 5, 2, 30)
    metric = _choice(config, "metric", "euclidean", ("euclidean", "manhattan"))
    D = _distance(X, X, metric)
    neighbors = [np.flatnonzero(D[i] <= eps) for i in range(len(X))]
    core = np.asarray([len(items) >= min_samples for items in neighbors])
    labels = np.full(len(X), -2, dtype=int)
    cluster = 0
    for i in range(len(X)):
        if labels[i] != -2:
            continue
        if not core[i]:
            labels[i] = -1
            continue
        labels[i] = cluster
        queue = list(neighbors[i])
        cursor = 0
        while cursor < len(queue):
            point = queue[cursor]
            cursor += 1
            if labels[point] == -1:
                labels[point] = cluster
            if labels[point] != -2:
                continue
            labels[point] = cluster
            if core[point]:
                queue.extend(int(item) for item in neighbors[point] if labels[item] in (-2, -1))
        cluster += 1
    labels[labels == -2] = -1
    return _clustering_result(
        raw_X, y, labels, D, {"noise_count": int(np.count_nonzero(labels < 0)),
                              "core_count": int(core.sum()), "eps": eps, "min_samples": min_samples}, started,
        core_mask=core.tolist(),
    )


def run_numeric(algorithm, raw_X, y, config):
    """Run one numeric experiment. raw_X must be finite with exactly two features."""
    started = time.perf_counter()
    raw_X = np.asarray(raw_X, dtype=float)
    if raw_X.ndim != 2 or raw_X.shape[1] != 2 or len(raw_X) < 10 or not np.isfinite(raw_X).all():
        raise ClassicError("数值实验需要至少 10 行、2 个有限数值特征。")
    y_array = None if y is None else np.asarray(y, dtype=int)
    if y_array is not None and y_array.shape != (len(raw_X),):
        raise ClassicError("标签数量必须与样本数量一致。")
    X, offset, scale = _transform(raw_X, _choice(config, "preprocess", "none", ("none", "zscore", "minmax")))
    supervised = {"tree", "cart", "knn", "bp", "adaboost"}
    if algorithm in supervised:
        if y_array is None or len(np.unique(y_array)) < 2:
            raise ClassicError("分类实验需要至少两个类别的真实标签，请使用内置带标签数据。")
        if y_array.min() < 0:
            raise ClassicError("类别标签应为从 0 开始的非负整数。")
        if algorithm == "tree" or algorithm == "cart":
            return _run_tree(algorithm, raw_X, X, y_array, config, started, offset, scale)
        if algorithm == "knn":
            return _run_knn(raw_X, X, y_array, config, started, offset, scale)
        if algorithm == "bp":
            return _run_bp(raw_X, X, y_array, config, started, offset, scale)
        return _run_adaboost(raw_X, X, y_array, config, started, offset, scale)
    if algorithm == "k-medoids":
        return _run_kmedoids(raw_X, X, y_array, config, started)
    if algorithm == "hierarchical":
        return _run_hierarchical(raw_X, X, y_array, config, started)
    if algorithm == "dbscan":
        return _run_dbscan(raw_X, X, y_array, config, started)
    raise ClassicError("未知的数值算法。")


def _association_rules(itemsets, transactions_count, min_confidence, min_lift):
    rules = []
    for itemset, support_count in itemsets.items():
        if len(itemset) < 2:
            continue
        items = sorted(itemset)
        for size in range(1, len(items)):
            for antecedent in itertools.combinations(items, size):
                consequent = tuple(sorted(set(items) - set(antecedent)))
                confidence = support_count / itemsets[antecedent]
                lift = confidence / (itemsets[consequent] / transactions_count)
                if confidence + 1e-12 >= min_confidence and lift + 1e-12 >= min_lift:
                    rules.append({
                        "antecedent": list(antecedent), "consequent": list(consequent),
                        "support": support_count / transactions_count, "confidence": confidence, "lift": lift,
                    })
    rules.sort(key=lambda rule: (-rule["lift"], -rule["confidence"], -rule["support"], rule["antecedent"]))
    return rules


def _association_result(algorithm, transactions, itemsets, config, started, **extra):
    count = len(transactions)
    rules = _association_rules(itemsets, count, config["min_confidence"], config["min_lift"])
    rows = [{"items": list(itemset), "count": support, "support": support / count, "length": len(itemset)}
            for itemset, support in itemsets.items()]
    rows.sort(key=lambda row: (-row["support"], -row["length"], row["items"]))
    return {
        "kind": "association", "algorithm": algorithm, "features": [], "points": [], "true_labels": None, "labels": [],
        "transactions": [list(row) for row in transactions], "itemsets": rows[:150], "rules": rules[:150],
        "metrics": {"transactions": count, "unique_items": len(set().union(*map(set, transactions))),
                    "itemset_count": len(itemsets), "rule_count": len(rules),
                    "runtime_ms": round((time.perf_counter() - started) * 1000, 2)},
        "config": config, **extra,
    }


def _run_apriori(transactions, config, started):
    counts = Counter(item for row in transactions for item in row)
    minimum = config["min_support"] * len(transactions)
    itemsets = {tuple(sorted((item,))): count for item, count in counts.items() if count + 1e-12 >= minimum}
    levels = [{"level": 1, "count": len(itemsets)}]
    current = list(itemsets)
    for level in range(2, config["max_len"] + 1):
        candidates = set()
        for left, right in itertools.combinations(current, 2):
            if left[:-1] != right[:-1]:
                continue
            candidate = tuple(sorted(set(left) | set(right)))
            if len(candidate) != level:
                continue
            if all(tuple(sorted(subset)) in itemsets for subset in itertools.combinations(candidate, level - 1)):
                candidates.add(candidate)
        next_counts = {}
        for candidate in candidates:
            support = sum(set(candidate).issubset(row) for row in transactions)
            if support + 1e-12 >= minimum:
                next_counts[candidate] = support
        itemsets.update(next_counts)
        current = list(next_counts)
        levels.append({"level": level, "count": len(current)})
        if not current:
            break
    return _association_result("apriori", transactions, itemsets, config, started, levels=levels)


def _run_fp_growth(transactions, config, started):
    minimum = config["min_support"] * len(transactions)
    counts = Counter(item for row in transactions for item in row)
    frequent = {item: count for item, count in counts.items() if count + 1e-12 >= minimum}
    order = {item: (-count, item) for item, count in frequent.items()}
    itemsets = {tuple(sorted((item,))): count for item, count in frequent.items()}
    levels = [{"level": 1, "count": len(itemsets)}]

    def build_tree(rows):
        root = {"name": "∅", "count": len(rows), "children": {}}
        header = defaultdict(list)
        for items, weight in rows:
            filtered = sorted((item for item in items if item in frequent), key=lambda item: order[item])
            node = root
            for item in filtered:
                if item not in node["children"]:
                    child = {"name": item, "count": 0, "children": {}}
                    node["children"][item] = child
                    header[item].append(child)
                node = node["children"][item]
                node["count"] += weight
        return root, header

    def mine(rows, suffix):
        if not rows:
            return
        root, header = build_tree(rows)
        for item in sorted(header, key=lambda value: order[value]):
            support = sum(node["count"] for node in header[item])
            itemset = tuple(sorted((item,) + suffix))
            if len(itemset) > config["max_len"] or support + 1e-12 < minimum:
                continue
            itemsets[itemset] = support
            conditional = []
            for node in header[item]:
                path = []
                # Recover a path by a small root-to-node search; trees on teaching data are compact.
                def visit(current, trail):
                    if current is node:
                        path.extend(trail)
                        return True
                    for child in current["children"].values():
                        if visit(child, trail + [current["name"]]):
                            return True
                    return False
                visit(root, [])
                if path:
                    conditional.append((path, node["count"]))
            mine(conditional, itemset)

    mine([(list(row), 1) for row in transactions], ())
    levels.extend({"level": level, "count": sum(1 for items in itemsets if len(items) == level)}
                  for level in range(2, config["max_len"] + 1))
    for level in levels:
        if level["count"] == 0:
            break

    def public_tree(node):
        return {"name": node["name"], "count": node["count"],
                "children": [public_tree(child) for child in sorted(node["children"].values(), key=lambda child: order.get(child["name"], (0, child["name"])))]}

    root, _ = build_tree([(list(row), 1) for row in transactions])
    return _association_result("fp-tree", transactions, itemsets, config, started, levels=levels, tree=public_tree(root))


def run_association(algorithm, raw_transactions, raw_config):
    started = time.perf_counter()
    if not isinstance(raw_transactions, list) or not 2 <= len(raw_transactions) <= 300:
        raise ClassicError("请输入 2–300 条事务，每行一条。")
    transactions = []
    for row in raw_transactions:
        if not isinstance(row, list):
            raise ClassicError("事务格式应为字符串数组的列表。")
        items = sorted({str(item).strip() for item in row if str(item).strip()})
        if not items or len(items) > 30:
            raise ClassicError("每条事务应包含 1–30 个不同项目。")
        transactions.append(items)
    config = {
        "min_support": _number(raw_config, "min_support", 0.25, 0.01, 1),
        "min_confidence": _number(raw_config, "min_confidence", 0.6, 0.01, 1),
        "min_lift": _number(raw_config, "min_lift", 1.0, 0, 10),
        "max_len": _integer(raw_config, "max_len", 4, 2, 6),
    }
    if algorithm == "apriori":
        return _run_apriori(transactions, config, started)
    if algorithm == "fp-tree":
        return _run_fp_growth(transactions, config, started)
    raise ClassicError("未知的关联规则算法。")
