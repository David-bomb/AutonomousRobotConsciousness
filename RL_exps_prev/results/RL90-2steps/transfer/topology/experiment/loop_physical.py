from common import *
from topology import conditional, adjustment, engine, FLOAT
import collections

def main():
    folder = HERE / 'loop48'
    folder.mkdir(exist_ok=True)
    rows = select('original', 44, 48)
    ids = ['control', 'familyPlan', 'loopPlan', 'probePlanRisk', 'loopProbeRisk']
    write(folder / 'bank.json', {'maps': [[r['name'], r['geometry']] for r in rows], 'ids': ids, 'source': 'original', 'offset': 44, 'purpose': 'separate correction of loop morphology; does not enter final selection'})
    ctrl = base()
    for ix, r in enumerate(rows):
        dest = folder / (r['name'] + '.json')
        if dest.exists():
            continue
        Q = {}
        S = {}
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
                if key not in Q:
                    Q[key] = np.asarray(ctrl.scores(v, pair)).copy()
                q = Q[key]
                b = int(q.argmax())
                act = b
                if name != 'control':
                    native = 'loopfixed.dll' if name.startswith('loop') else 'probe.dll'
                    fk = (v, pair, native)
                    if fk not in S:
                        sample = conditional(v, pair, native=native)
                        extra = None
                        if sample is not None:
                            extra = np.empty((3, 8, 7))
                            lib = engine('maps.bin', native)
                            lib.probe_readout.argtypes = [FLOAT]
                            lib.probe_readout(extra)
                        S[fk] = (sample, extra)
                    sample, extra = S[fk]
                    risk = name in ('loopProbeRisk', 'probePlanRisk')
                    s = (sample, extra) if risk and sample is not None else sample
                    act = int(adjustment(v, q, s, 'probePlanRisk' if risk else 'familyPlan', pair).argmax())
                    if act != b:
                        changes.append([env.steps, b, act, [v.fuel, v.health], v.position])
                acts.append(str(act))
                pair = (v.fuel_distance, v.repair_distance)
                env.step(MOVES[act])
                assert env.moved
                if first is None and (env.refuels or env.repairs):
                    first = [env.steps, 'F' if env.refuels else 'R']
            result[name] = {'outcome': env.status.name, 'actions': ''.join(acts), 'both': bool(env.refuels and env.repairs), 'first': first, 'end': [env.position, env.fuel, env.health], 'changes': changes}
        write(dest, {'name': r['name'], 'family': r['family'], 'geometry': r['geometry'], 'tier': r['tier'], 'results': result})
        if (ix + 1) % 12 == 0:
            print('loop physical', ix + 1, flush=True)
    rr = [json.loads((folder / (r['name'] + '.json')).read_bytes()) for r in rows]
    summary = {}
    for k in ids:
        trips = [r['results'][k] for r in rr]
        summary[k] = {'outcomes': dict(collections.Counter((z['outcome'] for z in trips))), 'first': sum((bool(z['first']) for z in trips)), 'both': sum((z['both'] for z in trips)), 'changed': sum((len(z['changes']) for z in trips)), 'paired': {str([a, b]): [r['name'] for r in rr if (r['results']['control']['outcome'] == 'SUCCESS', r['results'][k]['outcome'] == 'SUCCESS') == (a, b)] for a, b in [(False, True), (True, False)]}}
    write(folder / 'summary.json', summary)
    print(summary, flush=True)
if __name__ == '__main__':
    main()
