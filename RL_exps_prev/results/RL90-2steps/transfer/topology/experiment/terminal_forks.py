from common import *
from topology import conditional
from fork_model import proposals
import argparse, time

def drive(env, ctrl, qcache, prefix=(), probe=None):
    acts = []
    pair = (None, None)
    events = []
    first = None
    while env.status is Status.RUNNING:
        v = env.view
        key = (v, pair)
        if env.steps < len(prefix):
            a = prefix[env.steps]
        else:
            if key not in qcache:
                qcache[key] = np.asarray(ctrl.scores(v, pair)).copy()
            q = qcache[key]
            a = int(q.argmax())
            if probe and first is None:
                s = conditional(v, pair, prior='maps6400.bin', native='connected.dll')
                if s is not None:
                    t = conditional(v, pair, prior='maps6400.bin', native='joint.dll')
                    options = proposals(v, pair, q, s, t)
                    if options:
                        for priority, opt, x in options[:2]:
                            events.append((priority, opt, x, env.steps, a))
        acts.append(a)
        pair = (v.fuel_distance, v.repair_distance)
        env.step(MOVES[a])
        assert env.moved
        if first is None and (env.refuels or env.repairs):
            first = [env.steps, 'F' if env.refuels else 'R']
    return ({'actions': ''.join(map(str, acts)), 'outcome': env.status.name, 'both': bool(env.refuels and env.repairs), 'first': first, 'end': [env.position, env.fuel, env.health]}, events)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--maps', type=int, required=True)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    rows = bank('large')[6400:]
    rng = np.random.default_rng(157903)
    rng.shuffle(rows)
    rows = rows[a.start:a.start + a.maps]
    folder = HERE / a.output
    folder.mkdir(exist_ok=True)
    write(folder / 'bank.json', {'source': 'large[6400:8000]', 'prior': 'large[:6400]', 'maps': [[r['name'], r['geometry']] for r in rows], 'seed': 157903})
    ctrl = base()
    for ix, r in enumerate(rows):
        dest = folder / (r['name'] + '.json')
        if dest.exists():
            continue
        qcache = {}
        control, events = drive(env_for(r), ctrl, qcache, probe=True)
        selected = []
        acts = list(map(int, control['actions']))
        candidate_count = len(events)
        limit = 3 if control['outcome'] != 'SUCCESS' else 2
        for event in sorted(events, key=lambda e: (-e[0], e[3], e[1])):
            if all((abs(other[3] - event[3]) >= 3 for other in selected)):
                selected.append(event)
            if len(selected) == limit:
                break
        branches = []
        for priority, opt, x, t, chosen in selected:
            result, _ = drive(env_for(r), ctrl, qcache, acts[:t] + [opt])
            assert control['actions'][:t] == result['actions'][:t] and result['actions'][t] != control['actions'][t]
            branches.append({'t': t, 'base': chosen, 'alternative': opt, 'features': x.tolist(), 'priority': priority, 'result': result})
        write(dest, {'name': r['name'], 'geometry': r['geometry'], 'family': r['family'], 'tier': r['tier'], 'control': control, 'branches': branches, 'candidates': candidate_count})
        if (ix + 1) % 20 == 0:
            print('terminal labels', ix + 1, flush=True)
if __name__ == '__main__':
    main()
