from common import *
from topology import conditional
from value_model import action_features
from importlib import import_module
from maze.grid import destination
from datetime import datetime
import argparse
TUTOR = import_module('results.RL-2steps.shared.teacher')

def collect(n, start, store):
    rows = bank('large')[6400:]
    rng = np.random.default_rng(821427)
    rng.shuffle(rows)
    rows = rows[start:start + n]
    folder = HERE / store
    folder.mkdir(exist_ok=True)
    ctrl = base()
    write(folder / 'bank.json', {'maps': [[r['name'], r['geometry']] for r in rows], 'donors': 'large[:6400]', 'teacher': 'privileged large[6400:8000]', 'seed': 821427})
    for i, r in enumerate(rows):
        dest = folder / (r['name'] + '.npz')
        if dest.exists():
            continue
        env = env_for(r)
        teacher = TUTOR.Teacher(env.level)
        prev = (None, None)
        records = []
        actions = []
        sampler = np.random.default_rng(int(r['geometry'][:12], 16))
        offset = int(sampler.integers(3))
        while env.status is Status.RUNNING and env.steps < 72 and (not (env.refuels or env.repairs)):
            v = env.view
            labels = teacher.scores(env)
            legal = np.array([destination(v.window, (1, 1), m) is not None for m in MOVES])
            q = np.asarray(ctrl.scores(v, prev))
            own = int(q.argmax())
            best = labels == labels.min()
            active = labels.min() < TUTOR.INF
            act = own
            if active and (i % 4 == 0 or (labels[own] >= TUTOR.INF and i % 3) or (i % 4 == 1 and sampler.random() < 0.4)):
                act = int(sampler.choice(np.flatnonzero(best)))
            if not active and i % 2 == 0:
                break
            if legal.sum() > 1 and (env.steps % 3 == offset or env.steps == 0 or (active and labels[own] >= TUTOR.INF)):
                sample = conditional(v, prev, prior='maps6400.bin', native='connected.dll')
                if sample is not None:
                    X = action_features(v, prev, q, sample)
                    g = teacher.gradients(env)
                    records.append((X.astype('f2'), legal, labels, own, sample[2].astype('f2'), g, env.steps))
            actions.append(act)
            prev = (v.fuel_distance, v.repair_distance)
            env.step(MOVES[act])
            assert env.moved
        data = dict(name=r['name'], geometry=r['geometry'], tier=r['tier'], family=r['family'], actions=np.asarray(actions, 'u1'), outcome=env.status.name, first=(env.refuels > 0, env.repairs > 0))
        if records:
            data.update(dict(zip(('x', 'mask', 'labels', 'own', 'info', 'grad', 't'), map(np.stack, zip(*records)))))
        tmp = dest.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, **data)
        tmp.replace(dest)
        if (i + 1) % 40 == 0:
            print('train-data', i + 1, datetime.now().isoformat(timespec='seconds'), flush=True)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--maps', type=int, required=True)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    collect(args.maps, args.start, args.output)
