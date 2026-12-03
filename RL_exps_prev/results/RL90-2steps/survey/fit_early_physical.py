"""Fit regularised pair comparisons and a baseline failure probability on disjoint maps."""
import json
import numpy as np
from early_physical_policy import HERE, features


def logistic(x, y, w, penalty):
    b = np.zeros(x.shape[1])
    reg = np.full(len(b), penalty)
    for _ in range(32):
        pred = 1/(1+np.exp(-np.clip(x @ b, -30, 30)))
        grad = x.T @ ((pred-y)*w) + reg*b
        hessian = (x.T * (w*pred*(1-pred))) @ x + np.diag(reg)
        step = np.linalg.solve(hessian, grad)
        b -= step
        if np.max(abs(step)) < 1e-9:
            break
    return b


def read():
    groups = [[], []]
    for i in range(600):
        with np.load(HERE / "early-physical-data" / f"{i:05}.npz") as data:
            states = zip(*(data[k] for k in ("image", "perm", "prior", "aux", "labels")))
            for image, perm, prior, aux, labels in states:
                x, s = features(image, perm, prior, aux)
                groups[int(i % 7 == 0)].append((i, x, np.r_[s, 1.], int(prior.argmax()), labels))
    return groups


def fit(states):
    rows, weights, risk_x, risk_y, risk_w = [], [], [], [], []
    counts = {}
    for i, *_ in states:
        counts[i] = counts.get(i, 0)+1
    for i, x, s, own, y in states:
        positive, negative = np.where(y == 1)[0], np.where(y == 0)[0]
        for a in positive:
            for b in negative:
                rows.append(x[a]-x[b])
                weights.append(1 / (counts[i]*len(positive)*len(negative)))
        risk_x.append(s)
        risk_y.append(1.-y[own])
        risk_w.append(1 / counts[i])
    rank = logistic(np.array(rows), np.ones(len(rows)), np.array(weights), 2.)
    risk = logistic(np.array(risk_x), np.array(risk_y), np.array(risk_w), 1.)
    return rank, risk


def measure(states, rank, risk):
    wins = lost = mixed = base = 0
    squared = []
    for i, x, s, own, y in states:
        mixed += bool((y==1).any() and (y==0).any())
        idx = np.where(y >= 0, x @ rank, -1e6).argmax()
        base += int(y[own])
        wins += int(y[idx] > y[own])
        lost += int(y[idx] < y[own])
        prob = 1/(1+np.exp(-np.clip(s @ risk,-30,30)))
        squared.append((prob-(1-y[own]))**2)
    return dict(states=len(states), maps=len({s[0] for s in states}), mixed=mixed, base=base,
                rescued=wins, lost=lost, baseline_risk_brier=float(np.mean(squared)))


if __name__ == "__main__":
    fit_rows, validation = read()
    rank, risk = fit(fit_rows)
    result = {key:measure(data,rank,risk) for key,data in (("train",fit_rows),("geometry_validation",validation))}
    np.savez(HERE/"early-physical-weights.npz",rank=rank,risk=risk)
    (HERE/"early-physical-fit.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result,flush=True)
