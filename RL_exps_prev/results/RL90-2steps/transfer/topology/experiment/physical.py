from common import *
import argparse, collections, time

def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('source', choices=('original', 'sequence', 'dev'))
    cli.add_argument('offset', type=int)
    cli.add_argument('count', type=int)
    cli.add_argument('--ids', default='control')
    cli.add_argument('--store', required=True)
    a = cli.parse_args()
    folder = HERE / a.store
    folder.mkdir(exist_ok=True)
    rows = select(a.source, a.offset, a.count)
    ids = a.ids.split(',')
    ctrl = base()
    actual_seal = None
    if a.store.startswith('sequence-primary'):
        import types, importlib
        root = HERE / 'freeze-joint'
        reg = json.loads((root / 'seal.json').read_bytes())
        actual_seal = hashlib.sha256((root / 'seal.json').read_bytes()).hexdigest()
        assert all((hashlib.sha256((root / f).read_bytes()).hexdigest() == digest for f, digest in reg['files'].items()))
        pack = types.ModuleType('frozen_primary')
        pack.__path__ = [str(root)]
        sys.modules['frozen_primary'] = pack
        frozen = importlib.import_module('frozen_primary.topology')
        prepare, adjustment = (frozen.prepare, frozen.adjustment)
    elif ids != ['control']:
        from topology import adjustment, prepare
    write(folder / 'bank.json', {'source': a.source, 'maps': [(r['name'], r['geometry']) for r in rows], 'ids': ids, 'offset': a.offset, 'frozen': actual_seal})
    for ix, r in enumerate(rows):
        out = folder / (r['name'] + '.json')
        if out.exists():
            continue
        qcache = {}
        features = {}
        result = {}
        for name in ids:
            env = env_for(r)
            pair = (None, None)
            acts = []
            changes = []
            first = None
            while env.status is Status.RUNNING:
                v = env.view
                key = (v, pair)
                if key not in qcache:
                    qcache[key] = np.asarray(ctrl.scores(v, pair)).copy()
                q = qcache[key]
                act = int(q.argmax())
                if name != 'control':
                    observation = prepare(v, pair, name, features)
                    action = int(adjustment(v, q, observation, name, pair).argmax())
                    if action != act:
                        changes.append([env.steps, act, action, [v.fuel, v.health], v.position])
                    act = action
                acts.append(str(act))
                pair = (v.fuel_distance, v.repair_distance)
                env.step(MOVES[act])
                assert env.moved
                if first is None and (env.repairs or env.refuels):
                    first = [env.steps, 'F' if env.refuels else 'R']
            result[name] = {'actions': ''.join(acts), 'outcome': env.status.name, 'both': bool(env.refuels and env.repairs), 'first': first, 'changes': changes, 'end': [env.position, env.fuel, env.health]}
        write(out, {'name': r['name'], 'geometry': r['geometry'], 'family': r['family'], 'tier': r['tier'], 'results': result})
        if ix % 8 == 7:
            print('physical', ix + 1, flush=True)
    records = [json.loads((folder / (r['name'] + '.json')).read_bytes()) for r in rows]
    summary = {}
    for j in ids:
        trips = [s['results'][j] for s in records]
        summary[j] = {'outcomes': dict(collections.Counter((t['outcome'] for t in trips))), 'both': sum((t['both'] for t in trips)), 'first': sum((t['first'] is not None for t in trips)), 'changed': sum((len(t['changes']) for t in trips))}
        if 'control' in ids:
            summary[j]['paired'] = {str([a, b]): [s['name'] for s in records if (s['results']['control']['outcome'] == 'SUCCESS', s['results'][j]['outcome'] == 'SUCCESS') == (a, b)] for a, b in [(False, True), (True, False)]}
    write(folder / 'summary.json', summary)
    print(summary, flush=True)
if __name__ == '__main__':
    main()
