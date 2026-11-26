#!/usr/bin/env python3
"""Classificatore descrittivo dei 28 parametri verso le etichette di forma.

Modello: albero di decisione CART poco profondo, implementato in NumPy puro
(nessuna dipendenza da scikit-learn, che non e' disponibile negli ambienti di
questo pacchetto). Iperparametri ed etichette sono preregistrati in
`round_protocol`; l'importanza e' per permutazione sull'holdout.

Nessuna affermazione causale: e' una descrizione dei parametri che separano le
etichette nel campione osservato, con il confondimento di proposal/strato
riportato accanto. Con classi troppo rade il classificatore NON viene eseguito.
"""
import numpy as np

import feature_contract as fc
import round_protocol as rp


class ClassifierError(ValueError):
    """Classi insufficienti o dati non utilizzabili."""


def label_of(flat):
    """Etichetta unica preregistrata (priorita' plateau > riverberazione > spalla)."""
    occupancy = flat.get("occupancy80_first_second")
    decay = flat.get("decay_90_10_s")
    tail = flat.get("tail_level_2p5_3")
    reverb = flat.get("reverb_count")
    if occupancy is None or not np.isfinite(occupancy):
        return None, "occupancy80_first_second mancante"
    if reverb is None or not np.isfinite(reverb):
        return None, "reverb_count mancante"
    if occupancy >= 0.5:
        return "plateau", None
    if reverb >= 1:
        return "riverberazione", None
    if decay is None or not np.isfinite(decay) or tail is None or not np.isfinite(tail):
        return None, "decay_90_10_s o tail_level_2p5_3 mancanti"
    if decay >= 0.5 and tail > 0.05:
        return "spalla", None
    return "nessuna", None


class TreeNode:
    __slots__ = ("feature", "threshold", "left", "right", "value")

    def __init__(self):
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None
        self.value = None


def _gini(counts, total):
    if total <= 0:
        return 0.0
    probabilities = counts / float(total)
    return float(1.0 - np.sum(probabilities ** 2))


def _majority(y):
    values, counts = np.unique(y, return_counts=True)
    return values[int(np.argmax(counts))]


def _best_split(x, y, classes, min_leaf):
    best = None
    parent = _gini(np.array([np.sum(y == c) for c in classes]), len(y))
    index_of = {label: position for position, label in enumerate(classes)}
    for feature in range(x.shape[1]):
        order = np.argsort(x[:, feature], kind="stable")
        values = x[order, feature]
        labels = y[order]
        left_counts = np.zeros(len(classes))
        total_right = len(y)
        right_counts = np.array([np.sum(labels == c) for c in classes], dtype=float)
        for position in range(len(y) - 1):
            index = index_of[labels[position]]
            left_counts[index] += 1
            right_counts[index] -= 1
            left_total = position + 1
            right_total = total_right - left_total
            if left_total < min_leaf or right_total < min_leaf:
                continue
            if values[position] == values[position + 1]:
                continue
            threshold = 0.5 * (values[position] + values[position + 1])
            score = (left_total * _gini(left_counts, left_total) +
                     right_total * _gini(right_counts, right_total)) / float(len(y))
            if best is None or score < best[0] - 1e-12:
                best = (score, feature, float(threshold))
    if best is None:
        return None
    # Se nessuna divisione batte una foglia, non si divide.
    return best if best[0] < parent - 1e-12 else None


class DecisionTree:
    """CART deterministica con iperparametri preregistrati."""

    def __init__(self, max_depth=None, min_samples_leaf=None):
        spec = rp.CLASSIFIER
        self.max_depth = int(spec["max_depth"] if max_depth is None else max_depth)
        self.min_samples_leaf = int(
            spec["min_samples_leaf"] if min_samples_leaf is None else min_samples_leaf)
        self.classes_ = None

    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=object)
        if x.ndim != 2 or len(x) != len(y) or len(x) == 0:
            raise ClassifierError("matrice o etichette di forma inattesa")
        self.classes_ = np.unique(y)
        self.root_ = self._build(x, y, 0)
        return self

    def _build(self, x, y, depth):
        node = TreeNode()
        unique = np.unique(y)
        if depth >= self.max_depth or len(unique) == 1 or len(y) < 2 * self.min_samples_leaf:
            node.value = _majority(y)
            return node
        split = _best_split(x, y, self.classes_, self.min_samples_leaf)
        if split is None:
            node.value = _majority(y)
            return node
        _score, feature, threshold = split
        mask = x[:, feature] <= threshold
        if mask.all() or (~mask).all():
            node.value = _majority(y)
            return node
        node.feature = feature
        node.threshold = threshold
        node.left = self._build(x[mask], y[mask], depth + 1)
        node.right = self._build(x[~mask], y[~mask], depth + 1)
        return node

    def predict(self, x):
        x = np.asarray(x, dtype=float)
        return np.array([self._predict_one(row, self.root_) for row in x], dtype=object)

    def _predict_one(self, row, node):
        while node.value is None:
            node = node.left if row[node.feature] <= node.threshold else node.right
        return node.value

    def describe(self, feature_names):
        """Regole in forma leggibile (per il rapporto), senza inventare soglie."""
        rules = []

        def visit(node, prefix):
            if node.value is not None:
                rules.append(prefix + "-> " + str(node.value))
                return
            name = feature_names[node.feature]
            visit(node.left, prefix + "%s <= %.6g | " % (name, node.threshold))
            visit(node.right, prefix + "%s > %.6g | " % (name, node.threshold))

        visit(self.root_, "")
        return rules


def group_split(keys, fraction=0.7):
    """Split deterministico per circuito genitore (hash stabile della chiave)."""
    import hashlib
    train, holdout = [], []
    for position, key in enumerate(keys):
        digest = hashlib.sha256(str(int(key)).encode("ascii")).digest()
        uniform = int.from_bytes(digest[:8], "big") / float(2 ** 64)
        (train if uniform < fraction else holdout).append(position)
    return np.asarray(train, dtype=int), np.asarray(holdout, dtype=int)


def balanced_accuracy(tree, x, y):
    if len(y) == 0:
        return None
    predicted = tree.predict(x)
    recalls = []
    for label in np.unique(y):
        mask = y == label
        recalls.append(float(np.mean(predicted[mask] == label)))
    return float(np.mean(recalls)) if recalls else None


def confusion(tree, x, y, classes):
    predicted = tree.predict(x)
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    index = {label: position for position, label in enumerate(classes)}
    for truth, guess in zip(y, predicted):
        matrix[index[truth], index[guess]] += 1
    return matrix.tolist()


def fit_descriptive(records, feature_names=None):
    """Allena il classificatore descrittivo con guardie sulle classi rade.

    `records`: lista di dizionari con `theta` (lista 28), `flat` (feature nuove
    piatte), `split_group_key` e i metadati di gruppo/strato. Ritorna un rapporto
    serializzabile; con meno di 2 classi utili il modello NON viene allenato.
    """
    feature_names = list(fc.THETA_NAMES if feature_names is None else feature_names)
    spec = rp.CLASSIFIER
    usable, unlabeled = [], []
    for record in records:
        label, reason = label_of(record["flat"])
        if label is None:
            unlabeled.append({"task": record["task"], "reason": reason})
            continue
        usable.append((record, label))
    report = {"model": spec["model"], "max_depth": spec["max_depth"],
              "min_samples_leaf": spec["min_samples_leaf"],
              "labels": dict(rp.LABELS), "n_records": len(records),
              "n_labeled": len(usable), "n_unlabeled": len(unlabeled),
              "unlabeled_examples": unlabeled[:20],
              "feature_names": feature_names}
    if len(usable) < 40:
        report["state"] = "non eseguita: meno di 40 task etichettabili"
        return report
    keys = np.asarray([record["split_group_key"] for record, _label in usable], dtype=float)
    labels = np.asarray([label for _record, label in usable], dtype=object)
    theta = np.asarray([record["theta"] for record, _label in usable], dtype=float)
    train_index, holdout_index = group_split(keys, fraction=0.7)
    report["split"] = {"train": int(train_index.size), "holdout": int(holdout_index.size),
                       "rule": spec["split"]}
    if train_index.size == 0 or holdout_index.size == 0:
        report["state"] = "non eseguita: split per circuito vuoto"
        return report
    train_labels, holdout_labels = labels[train_index], labels[holdout_index]
    classes = sorted(set(labels.tolist()))
    kept = [label for label in classes
            if int(np.sum(train_labels == label)) >= int(spec["min_class_train"]) and
            int(np.sum(holdout_labels == label)) >= int(spec["min_class_test"])]
    excluded = [label for label in classes if label not in kept]
    report["classes"] = {
        "observed": classes, "kept": kept, "excluded": excluded,
        "support_train": {label: int(np.sum(train_labels == label)) for label in classes},
        "support_holdout": {label: int(np.sum(holdout_labels == label))
                            for label in classes},
        "guard": {"min_class_train": spec["min_class_train"],
                  "min_class_test": spec["min_class_test"]},
    }
    if len(kept) < 2:
        report["state"] = ("non eseguita: meno di 2 classi utili dopo le guardie "
                           "(nessuna classificazione inventata)")
        return report
    keep_mask = np.isin(labels, kept)
    keep_keys = keys[keep_mask]
    keep_theta = theta[keep_mask]
    keep_labels = labels[keep_mask]
    train_index, holdout_index = group_split(keep_keys, fraction=0.7)
    if min(train_index.size, holdout_index.size) == 0:
        report["state"] = "non eseguita: split per circuito vuoto dopo le guardie"
        return report
    tree = DecisionTree().fit(keep_theta[train_index], keep_labels[train_index])
    x_hold = keep_theta[holdout_index]
    y_hold = keep_labels[holdout_index]
    base = balanced_accuracy(tree, x_hold, y_hold)
    rng = np.random.default_rng(int(spec["importance_seed"]))
    importances = []
    for column in range(len(feature_names)):
        drops = []
        for _repeat in range(int(spec["importance_repeats"])):
            shuffled = x_hold.copy()
            shuffled[:, column] = shuffled[rng.permutation(len(shuffled)), column]
            value = balanced_accuracy(tree, shuffled, y_hold)
            if value is not None and base is not None:
                drops.append(base - value)
        importances.append({"feature": feature_names[column],
                            "importance_mean": (float(np.mean(drops)) if drops else None),
                            "importance_std": (float(np.std(drops)) if drops else None),
                            "n_repeats": len(drops)})
    def importance_key(item):
        # `None` (importanza non calcolabile) va in fondo; lo zero e' un valore
        # legittimo e non deve finire dopo i negativi per colpa di un `or`.
        value = item.get("importance_mean")
        return (-(value if value is not None else float("-inf")), item["feature"])

    importances.sort(key=importance_key)
    report.update({
        "state": "eseguita",
        "train_support": {label: int(np.sum(keep_labels[train_index] == label))
                          for label in kept},
        "holdout_support": {label: int(np.sum(y_hold == label)) for label in kept},
        "balanced_accuracy_holdout": base,
        "rules": tree.describe(feature_names),
        "confusion_holdout": confusion(tree, x_hold, y_hold, kept),
        "importance": importances,
        "caveat": spec["caveat"],
    })
    confounding = {}
    for record in keep_records(records, kept):
        label, _reason = label_of(record["flat"])
        key = (label, record.get("group", "?"), record.get("stratum", "?"))
        confounding[key] = confounding.get(key, 0) + 1
    report["confounding"] = [{"label": label, "group": group, "stratum": stratum,
                              "n": count}
                             for (label, group, stratum), count in sorted(confounding.items())]
    return report


def keep_records(records, kept_labels):
    out = []
    for record in records:
        label, _reason = label_of(record["flat"])
        if label in kept_labels:
            out.append(record)
    return out
