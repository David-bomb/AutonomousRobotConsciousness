from common import *

def model(path, x):
    with np.load(path) as f:
        p = dict(f)
    if 'drop' in p:
        x[:, :, p['drop']] = 0
    x = np.clip((x - p['mean']) / p['std'], -6, 6)
    h = np.tanh(x @ p['a'] + p['ab'])
    h = np.tanh(h @ p['b'] + h.mean(1)[:, None, :] @ p['pool'] + p['bb'])
    return h @ p['c'] + p['cb']

def main():
    rows = bank('large')
    items = {'x': [], 'labels': [], 'ids': [], 't': []}
    for f in sorted((HERE / 'site8000').glob('block-*.npz')):
        with np.load(f) as z:
            ix = np.array([int(rows[i]['geometry'][:8], 16) % 8 == 1 for i in z['ids']])
            for k in items:
                items[k].append(z[k][ix])
    a = {k: np.concatenate(v) for k, v in items.items()}
    truth = a['labels'][:, :, 1]
    kind = (truth[:, 2:4].sum(1) > 0).astype(int)
    N = len(kind)
    indices = np.arange(N)
    answer = {}
    true_probs = {}
    for name, path in [('stock', 'station.npz'), ('no_stock', 'station-no-stock.npz')]:
        raw = model(HERE / path, a['x'].astype('f4'))
        first = raw[:, :4, 1]
        prob = np.exp(first - first.max(1, keepdims=True))
        prob /= prob.sum(1, keepdims=True)
        ident = first.argmax(1)
        kpred = np.stack([prob[:, :2].sum(1), prob[:, 2:4].sum(1)], 1).argmax(1)
        pair = first.reshape(N, 2, 2)[indices, kind]
        cond = np.exp(pair - pair.max(1, keepdims=True))
        cond /= cond.sum(1, keepdims=True)
        tp = truth[:, :4].reshape(N, 2, 2)[indices, kind]
        label = tp.argmax(1)
        conditional_id = pair.argmax(1)
        true_probs[name] = cond[indices, label]
        results = {}
        for title, mask in [('all', np.ones(N, bool)), ('initial', a['t'] == 0), ('later', a['t'] > 0)]:
            mask = mask & (np.sum(truth > 0, 1) == 1)
            sel = np.flatnonzero(mask)
            results[title] = {'states': len(sel), 'first_kind': float((kpred[sel] == kind[sel]).mean()), 'first_site': float((truth[sel, ident[sel]] > 0).mean()), 'site_given_correct_kind': float((conditional_id[sel] == label[sel]).mean()), 'conditional_brier': float(((cond[sel, 1] - label[sel]) ** 2).mean()), 'true_site_given_kind_probability': float(cond[sel, label[sel]].mean())}
        answer[name] = results
    unique = np.sum(truth > 0, 1) == 1
    changes = true_probs['stock'] - true_probs['no_stock']
    indices = np.flatnonzero(unique)
    examples = []
    for t in [int(indices[np.argmax(changes[indices])]), int(indices[np.argmin(changes[indices])])]:
        examples.append({'map': rows[int(a['ids'][t])]['name'], 't': int(a['t'][t]), 'fuel_witness': not bool(kind[t]), 'truth_cond_prob_full': float(true_probs['stock'][t]), 'truth_cond_prob_missing': float(true_probs['no_stock'][t])})
    answer['examples'] = examples
    answer['maps'] = len(set(a['ids']))
    answer['method'] = 'Identical training groups, architecture, updates and seed. Remove only current F/H, reconstructed initial stocks, resource-only margins and their specific-site interactions. Conditional results compare only the two sites of the true type, among unambiguous witnessed cases.'
    write(HERE / 'station-stock-ablation.json', answer)
    print(answer, flush=True)
if __name__ == '__main__':
    main()
