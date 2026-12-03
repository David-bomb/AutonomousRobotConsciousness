from common import *
from collections import Counter
import argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    folder = HERE / a.source
    rows = []
    trip_count = Counter()
    for f in sorted(folder.glob('spatial-*.json')):
        s = json.loads(f.read_bytes())
        c = s['control']
        trip_count['control'] += 1
        trip_count['control_success'] += c['outcome'] == 'SUCCESS'
        for b in s['branches']:
            alt = b['result']
            y = int(alt['outcome'] == 'SUCCESS') - int(c['outcome'] == 'SUCCESS')
            service = int(alt['both']) - int(c['both'])
            first = int(bool(alt['first'])) - int(bool(c['first']))
            rows.append((b['features'], y, service, first, 1 / len(s['branches']), int(s['geometry'][:9], 16) % 5))
            trip_count['branches'] += 1
            trip_count['rescued'] += y > 0
            trip_count['lost'] += y < 0
            trip_count['same'] += y == 0
    X = np.array([r[0] for r in rows])
    target = np.array([r[1] + 0.13 * r[2] + 0.07 * r[3] for r in rows])
    sample = np.array([r[4] for r in rows])
    fold = np.array([r[5] for r in rows])
    rng = np.random.default_rng(451201)
    proj = rng.normal(0, 1 / np.sqrt(X.shape[1]), (X.shape[1], 40))

    def train(mask):
        x = X[mask]
        y = target[mask]
        w = sample[mask]
        mean = np.average(x, axis=0, weights=w)
        std = np.maximum(0.12, np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w)))
        z = np.clip((x - mean) / std, -3, 3)
        h = np.tanh(z @ proj)
        m = np.concatenate([np.ones((len(x), 1)), z, h], 1)
        penalty = np.diag([1] + [22] * z.shape[1] + [48] * h.shape[1])
        coef = np.linalg.solve(m.T @ (w[:, None] * m) + penalty, m.T @ (w * y))
        return dict(mean=mean, std=std, projection=proj, bias=coef[0], linear=coef[1:1 + z.shape[1]], nonlinear=coef[1 + z.shape[1]:])

    def predict(x, p):
        z = np.clip((x - p['mean']) / p['std'], -3, 3)
        return p['bias'] + z @ p['linear'] + np.tanh(z @ p['projection']) @ p['nonlinear']
    cv = np.zeros(len(rows))
    for f in range(5):
        cv[fold == f] = predict(X[fold == f], train(fold != f))
    y = np.array([r[1] for r in rows])
    diag = {str(t): [int((cv >= t).sum()), int(y[cv >= t].sum()), int((y[cv >= t] > 0).sum()), int((y[cv >= t] < 0).sum())] for t in (-0.01, 0.01, 0.03, 0.06, 0.1, 0.15, 0.2)}
    p = train(np.ones(len(X), bool))
    path = HERE / a.output
    np.savez(path, **p)
    write(path.with_suffix('.json'), {'measurements': dict(trip_count), 'cv_grouped_by_geometry': diag, 'fit_bounds': [float(v) for v in np.quantile(predict(X, p), [0, 0.25, 0.5, 0.75, 0.95, 1])], 'weights': hashlib.sha256(path.read_bytes()).hexdigest(), 'seed': 451201, 'source': a.source})
    print(dict(trip_count), diag, flush=True)
if __name__ == '__main__':
    main()
