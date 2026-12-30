"""Session-held-out ridge regression and restricted label permutation tests."""

from pathlib import Path
import csv
import json

import numpy as np

from . import N_SHUFFLES, SEED, WORDS

MODELS = ("eeg", "peripheral", "visual")


def folds(sessions):
    """Each test row belongs to a wholly unobserved session."""
    if len(np.unique(sessions)) < 2:
        raise ValueError("Need at least two sessions")
    for s in np.unique(sessions):
        yield np.flatnonzero(sessions != s), np.flatnonzero(sessions == s)


def projection(train, test):
    """Linear operator mapping the training targets to ridge scores at test points."""
    mean = train.mean(0)
    scale = train.std(0)
    scale[scale < 1e-12] = 1.
    a = (train - mean) / scale
    b = (test - mean) / scale
    k = (a @ a.T) / a.shape[1]
    cross = (b @ a.T) / a.shape[1]
    h = np.linalg.solve(k + np.eye(len(k)), cross.T).T
    # Center the targets in training, then add the training intercept.
    return h - h.mean(1, keepdims=True) + 1. / len(train)


def permutations(y, run, n, seed):
    rng = np.random.default_rng(seed)
    labels = np.tile(y, (n + 1, 1))
    for r in np.unique(run):
        idx = np.flatnonzero(run == r)
        labels[1:, idx] = rng.permuted(labels[1:, idx], axis=1)
    return labels


def decode(x, y, session, run, n=N_SHUFFLES, seed=SEED):
    if (x.ndim != 2 or x.shape[0] != len(y) or not np.isfinite(x).all()
            or y.shape != session.shape or y.shape != run.shape
            or not np.array_equal(np.unique(y), np.arange(4))):
        raise ValueError("Invalid features, labels or groups")
    if any(len(np.unique(session[run == r])) != 1 for r in np.unique(run)):
        raise ValueError("A run must belong to one session")
    labels = permutations(y, run, n, seed)
    targets = np.eye(4)[labels]
    scores = np.empty_like(targets)
    for train, test in folds(session):
        if not all(len(np.unique(y[ix])) == 4 for ix in [train, test]):
            raise ValueError("Each split needs all four words")
        # This projection depends only on X. Multiplying by each shuffled training
        # target matrix refits the same ridge model without repeating the solve.
        h = projection(x[train], x[test])
        scores[:, test] = h @ targets[:, train]
    guessed = scores.argmax(-1)
    correct = guessed == labels
    balanced = np.mean([np.sum(correct & (labels == i), axis=1) / np.sum(y == i)
                        for i in range(4)], axis=0)
    pred = guessed[0]
    cm = np.bincount(y * 4 + pred, minlength=16).reshape(4, 4)
    folds_out = []
    for train, test in folds(session):
        folds_out.append(dict(session=int(session[test[0]]), train=len(train),
                              total=len(test), correct=int(correct[0, test].sum())))
    count = int(np.count_nonzero(balanced[1:] >= balanced[0] - 1e-12))
    return dict(
        total=len(y), features=x.shape[1], correct=int(correct[0].sum()),
        balanced_accuracy=float(balanced[0]), accuracy=float(correct[0].mean()),
        matrix=cm.tolist(), folds=folds_out, exceedances=count, p=(count+1)/(n+1),
        null=np.round(balanced[1:], 7).tolist(),
        scores=scores[0].round(8).tolist(), predicted=pred.tolist(), actual=y.tolist(),
        session=session.tolist(),
    )


def evaluate(data, n=N_SHUFFLES):
    results = {}
    for key in MODELS:
        prefix = "visual_" if key == "visual" else ""
        r = decode(data[key], data[prefix+"y"], data[prefix+"session"],
                   data[prefix+"run"], n)
        r["trial"] = data[prefix + "trial"].tolist()
        r["run"] = (data[prefix + "run"] % 5 + 1).tolist()
        results[key] = r
    return results


def write_results(results, dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    summary = {}
    with (dest / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["analysis", "session", "run", "trial", "prompt", "predicted",
                      *["score_" + w.lower() for w in WORDS]])
        for key, r in results.items():
            summary[key] = {k: r[k] for k in ("total", "features", "correct", "balanced_accuracy",
                            "accuracy", "matrix", "folds", "exceedances", "p")}
            summary[key]["permutations"] = len(r["null"])
            for i, label in enumerate(r["actual"]):
                out.writerow([key, r["session"][i], r["run"][i], r["trial"][i], WORDS[label],
                              WORDS[r["predicted"][i]], *r["scores"][i]])
    (dest / "metrics.json").write_text(json.dumps(dict(words=WORDS, seed=SEED, results=summary),
                                                   indent=2) + "\n")
    with (dest / "null.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["shuffle", *MODELS])
        for j, vals in enumerate(zip(*(results[key]["null"] for key in MODELS)), 1):
            out.writerow([j, *vals])
