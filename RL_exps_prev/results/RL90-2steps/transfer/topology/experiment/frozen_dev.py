from common import *
import types, importlib, collections

def frozen(source, label):
    folder = HERE / source
    reg = json.loads((folder / 'seal.json').read_bytes())
    assert all((hashlib.sha256((folder / k).read_bytes()).hexdigest() == sha for k, sha in reg['files'].items()))
    pkg = types.ModuleType(label)
    pkg.__path__ = [str(folder)]
    sys.modules[label] = pkg
    return importlib.import_module(label + '.topology')

def main():
    freeze = json.loads((HERE / 'final-freeze.json').read_bytes())
    assert hashlib.sha256((HERE / freeze['frozen'] / 'seal.json').read_bytes()).hexdigest() == freeze['seal']
    folders = {'jointPlan': 'freeze-joint', freeze['candidate']: freeze['frozen']}
    modules = {k: frozen(s, 'frozen_dev_' + k) for k, s in folders.items()}
    ctrl = base()
    out = HERE / 'dev-final'
    out.mkdir(exist_ok=True)
    rows = select('dev', 0, 100)
    fit = json.loads((HERE / 'prior-training.json').read_bytes())['geometries']
    other = {r['geometry'] for r in bank('original') + bank('sequence')}
    assert not {r['geometry'] for r in rows} & (set(fit) | other)
    ids = ['control', *modules]
    write(out / 'bank.json', {'maps': [(r['name'], r['geometry']) for r in rows], 'ids': ids, 'source': 'dev', 'freeze': hashlib.sha256((HERE / 'final-freeze.json').read_bytes()).hexdigest(), 'modules': folders})
    for ix, r in enumerate(rows):
        path = out / (r['name'] + '.json')
        if path.exists():
            continue
        qcache = {}
        result = {}
        for name in ids:
            env = env_for(r)
            prev = (None, None)
            actions = []
            changes = []
            first = None
            while env.status is Status.RUNNING:
                v = env.view
                key = (v, prev)
                if key not in qcache:
                    qcache[key] = np.asarray(ctrl.scores(v, prev)).copy()
                q = qcache[key]
                act = old = int(q.argmax())
                if name != 'control':
                    mod = modules[name]
                    sample = mod.prepare(v, prev, name)
                    act = int(mod.adjustment(v, q, sample, name, prev).argmax())
                    if old != act:
                        changes.append([env.steps, old, act, [v.fuel, v.health], v.position])
                actions.append(str(act))
                prev = (v.fuel_distance, v.repair_distance)
                env.step(MOVES[act])
                assert env.moved
                if first is None and (env.refuels or env.repairs):
                    first = [env.steps, 'F' if env.refuels else 'R']
            result[name] = {'outcome': env.status.name, 'actions': ''.join(actions), 'both': bool(env.refuels and env.repairs), 'first': first, 'end': [env.position, env.fuel, env.health], 'changes': changes}
        write(path, {'name': r['name'], 'family': r['family'], 'geometry': r['geometry'], 'tier': r['tier'], 'results': result})
        if (ix + 1) % 20 == 0:
            print('frozen physical dev', ix + 1, flush=True)
    rr = [json.loads((out / (r['name'] + '.json')).read_bytes()) for r in rows]
    s = {}
    for k in ids:
        trips = [r['results'][k] for r in rr]
        s[k] = {'outcomes': dict(collections.Counter((r['outcome'] for r in trips))), 'both': sum((r['both'] for r in trips)), 'first': sum((r['first'] is not None for r in trips)), 'changed': sum((len(r['changes']) for r in trips)), 'paired': {str([a, b]): [r['name'] for r in rr if (r['results']['control']['outcome'] == 'SUCCESS', r['results'][k]['outcome'] == 'SUCCESS') == (a, b)] for a, b in [(False, True), (True, False)]}}
    write(out / 'summary.json', s)
    print(s, flush=True)
if __name__ == '__main__':
    main()
