"""E-0120. One fixed external measurement, issued only after owner authorization.

The separate --qa path uses generated toy fixtures only. Each policy executes in a
fresh process, under the exact pin used for its one original E-0018 dev measurement.
"""
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import datetime
import hashlib
import importlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
import zlib

SCRIPT = Path(__file__).resolve()
OUT = SCRIPT.parent
D = OUT.parents[1]
SELECTION = '7c88cb4d775892b11a20609c54d70b81cef062df3515ef66583c7d66c0dc8b18'
TEST = 'maze/datasets/diverse-100.jsonl'
SHA256 = '76ade35e9e76a6e03f7fc053aa2eb3d037c9a7c4c8d4d95f2eac10b41de36990'
GIT_BLOB = '939ff4940b8e76c66788ef01a40ae740258b1240'
PROFILES = {'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'OMP_NUM_THREADS': '1',
            'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'PYTHONHASHSEED': '0'}
QA = OUT/'qa'
PRIVATE = OUT/'private'


def pack(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()


def now():
    return datetime.datetime.now(datetime.UTC).isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def safe(p):
    assert p.is_relative_to(D) and '..' not in p.parts and p.resolve() == p
    assert all(not x.is_symlink() and not x.is_junction() for x in (p, *p.parents))
    return p


def take(p, expected=None):
    raw = safe(p).read_bytes()
    assert expected is None or sha(raw) == expected, p
    return raw


def put(p, obj):
    assert safe(p).is_relative_to(OUT)
    b = obj if isinstance(obj, bytes) else pack(obj)
    with p.open('xb') as f:
        assert f.write(b) == len(b)
        f.flush()
        os.fsync(f.fileno())
    assert p.stat().st_nlink == 1 and take(p) == b
    return sha(b)


def roster():
    data = json.loads(take(OUT/'selection.json', SELECTION))
    take(OUT/'select_dev.py', data['sha256_script'])
    items = data['records'][:5]
    assert [r['arm'] for r in items] == data['selected']
    assert len(set(data['selected'])) == len(set(r['model'] for r in items)) == 5
    return items


def code_check(r):
    root = safe(D/r['code'])
    pin = json.loads(take(root/'pin.json', r['pin']))
    files = pin['files']
    for name, digest in files.items():
        if name.endswith('.py'):
            p = safe(root/name)
            assert p.is_relative_to(root)
            take(p, digest)
    recipe = json.loads(take(root/'recipe.json', files['recipe.json']))
    assert recipe['cuda'] == PROFILES
    return root, files


def load(r):
    root, files = code_check(r)
    raw = take(D/r['state'], r['state_sha256'])
    assert all(os.environ[k] == v for k,v in PROFILES.items())
    assert not sys.flags.hash_randomization and sys.flags.safe_path
    import torch
    import numpy as np
    sys.path.insert(0, str(root))
    import scope113 as s
    import snap
    import lessons113 as sim
    from learn114 import ViewPolicy
    from measure import public
    native = importlib.import_module('evaluate115' if r['exp'] == 'E-0116' else 'evaluate117')
    assert s.cuda() == r['profile']
    arch = r['architecture']
    policy = ViewPolicy(arch)
    assert policy.size in (33605, 43781)
    state = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    weights = state['model']
    assert snap.fingerprint(weights) == r['model']
    if arch == 'direction':
        assert 'extra.weight' not in weights and r['effective'] == [arch, r['model']]
    else:
        from select117 import effective
        assert effective(arch, weights) == r['effective']
    policy.net.load_state_dict(weights, strict=True)
    policy.net.requires_grad_(False).eval()
    assert not policy.net.training and all(not p.requires_grad for p in policy.net.parameters())
    assert all(torch.isfinite(p).all().item() for p in policy.net.parameters())
    assert snap.fingerprint(policy.net.state_dict()) == r['model']
    assert torch.are_deterministic_algorithms_enabled() and not torch.backends.cuda.matmul.allow_tf32
    loaded = {}
    for mod in tuple(sys.modules.values()):
        origin = getattr(mod, '__file__', None)
        if not origin or not Path(origin).is_relative_to(D/'results'):
            continue
        p = safe(Path(origin))
        assert p == SCRIPT or p.is_relative_to(root), p
        if p != SCRIPT:
            name = p.relative_to(root).as_posix()
            take(p, files[name])
            loaded[name] = files[name]
    assert {'learn114.py', 'lessons113.py', 'maze/environment.py', 'policy.py',
            'navigator113.py', 'direction116.py', 'snap.py', 'measure.py'} <= loaded.keys()
    return SimpleNamespace(policy=policy, sim=sim, native=native, public=public, snap=snap,
                           np=np, loaded=sha(pack(loaded)))


def play(api, rows, journal, progress=False):
    """Same order and width as travel(). No search, label, reference policy or path."""
    sim, policy, np = api.sim, api.policy, api.np
    actors, records = [], []
    for row in rows:
        L = sim.original(row)
        a = sim.Ride(None, SimpleNamespace(level=L), exact=True)
        assert a.env.steps == 0 and a.env.position == L.start and a.env.health_period == 2
        assert (a.env.fuel, a.env.health) == (row['fuel'], row['health'])
        assert a.env.limit == 8*len(L.grid)*len(L.grid[0])
        actors.append(a)
        records.append(dict(name=row['name'], family=row['family'], trace=[], seen={'F':0,'R':0}))
    active = list(range(len(actors)))
    tick = 0
    while active:
        tick += 1
        remain = []
        for offset in range(0, len(active), 32):
            ids = active[offset:offset+32]
            views = [actors[i].view() for i in ids]
            batch_id = sha(pack([tick, offset, ids]))
            obs = [api.public(v) for v in views]
            enc = [policy.encode(v) for v in views]
            logits = policy.scores(enc + [enc[0]]*(32-len(enc)), None)
            assert logits.shape == (32, 8) and logits.dtype == np.float32 and np.isfinite(logits).all()
            chosen = []
            for slot, i in enumerate(ids):
                action = int(logits[slot].argmax())
                chosen.append(action)
                records[i]['trace'].append([batch_id, slot, obs[slot], logits[slot].tobytes().hex(), action])
                for c in 'FR':
                    if not records[i]['seen'][c] and any(c in row for row in views[slot].window):
                        records[i]['seen'][c] = tick
            line = pack([tick, offset, ids, chosen]) + b'\n'
            assert journal.write(line) == len(line)
            journal.flush()
            for i, action in zip(ids, chosen, strict=True):
                if not actors[i].step(action):
                    remain.append(i)
        active = remain
        if progress and tick % 1024 == 0:
            os.fsync(journal.fileno())
            print('tick', tick, 'active', len(active), flush=True)
    for a, record in zip(actors, records, strict=True):
        env = a.env
        success = env.status == sim.Status.SUCCESS
        assert success == (env.position == env.level.goal)
        assert env.status != sim.Status.RUNNING and env.steps == len(record['trace']) > 0
        record['ride'] = dict(commands=a.commands.decode('ascii'), success=success, status=env.status.name,
                              steps=env.steps, bumps=a.bumps, repeats=a.repeats, diagonal=a.diagonal,
                              services=a.services, refuels=env.refuels, repairs=env.repairs)
        record['limit'] = env.limit
    return records


def synthetic(api):
    fixtures = [('AB', 1, 1), ('BA', 3, 5), ('A..B', 5, 6), ('B.R.A', 7, 1),
                ('AF..B', 1, 5), ('B.FR.A', 8, 2), ('A.F.R..B', 3, 2)]
    rows = []
    for i in range(35):
        line, fuel, health = fixtures[i % len(fixtures)]
        grid = list(line) if i % 2 else [line]
        rows.append(dict(name=f'toy-{i:02d}', family='toy', grid=grid, fuel=fuel, health=health))
    tasks = [api.sim.Map(row).task() for row in rows]
    orig, got = io.BytesIO(), io.BytesIO()
    expected = api.native.travel(api.policy, tasks, orig)
    actual = play(api, rows, got)
    assert got.getvalue() == orig.getvalue()
    for x, y in zip(expected, actual, strict=True):
        assert x['source'] == y['name'] and x['seen'] == y['seen']
        assert x['trace'] == y['trace']
        assert y['ride'] == {k:v for k,v in x['ride'].items() if k != 'actual_return'}
    assert len({len(e['trace']) for e in actual}) > 1
    return dict(n=len(actual), steps=sum(len(e['trace']) for e in actual),
                trace_sha=sha(pack(actual)), commands_sha=sha(got.getvalue()), native_parity=True)


def validate(raw):
    lf = raw.replace(b'\r\n', b'\n')
    encodings = (raw, lf, lf.replace(b'\n', b'\r\n'))
    assert SHA256 in {sha(b) for b in encodings}
    assert GIT_BLOB in {hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest() for b in encodings}
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    assert len(rows) == len({row['name'] for row in rows}) == 100
    assert sorted(Counter(row['family'] for row in rows).values()) == [10]*10
    for row in rows:
        g = row['grid']
        assert type(row['name']) is str and type(row['family']) is str
        assert type(row['fuel']) is type(row['health']) is int
        assert 1 <= min(row['fuel'], row['health']) <= max(row['fuel'], row['health']) <= 100
        assert 0 < len(g) <= 64 and 0 < len(g[0]) <= 64 and all(len(r) == len(g[0]) for r in g)
        chars = ''.join(g)
        assert set(chars) <= set('ABFR.#') and chars.count('A') == chars.count('B') == 1
        assert chars.count('F') + chars.count('R') <= 18
    return sorted(rows, key=lambda x:x['name'])


def anchor(digest):
    registration = json.loads(take(OUT/'registration.json', digest))
    assert registration['selection'] == SELECTION and registration['dataset'] == SHA256
    assert registration['oid'] == GIT_BLOB and registration['path'] == TEST
    assert registration['budget'] == [5,100,1]
    assert registration['names'] == [r['arm'] for r in roster()]
    assert registration['runner'] == sha(take(SCRIPT))
    take(OUT/'verify.py', registration['auditor'])
    qa = json.loads(take(QA/'pass.json', registration['qa']))
    assert qa['runner'] == registration['runner'] and qa['selection'] == SELECTION
    assert len(qa['evidence']) == 5
    for i, h in enumerate(qa['evidence'], 1):
        passed = json.loads(take(QA/f'M{i}.json', h))
        assert passed['native_parity'] and passed['n'] == 35 and passed['arm'] == registration['names'][i-1]
    return registration


def worker(rank, mode, digest):
    assert 1 <= rank <= 5 and mode in ('qa','issue')
    r = roster()[rank-1]
    label = f'M{rank}'
    if mode == 'issue':
        anchor(digest)
        raw = sys.stdin.buffer.read()
        token = json.loads(take(PRIVATE/f'{label}.json'))
        assert token == dict(rank=rank, arm=r['arm'], model=r['model'], registration=digest)
        folder = safe(PRIVATE/label)
        folder.mkdir()
        put(folder/'started.json', dict(time=now(), token=token, raw=sha(raw)))
        rows = validate(raw)
        assert json.loads(take(PRIVATE/'input.json'))['raw'] == sha(raw)
    else:
        assert digest == SELECTION and not os.path.lexists(QA/f'{label}.json')
    start = time.monotonic()
    api = load(r)
    if mode == 'qa':
        result = synthetic(api)
    else:
        passed = json.loads(take(QA/f'{label}.json'))
        assert passed['loaded'] == api.loaded and passed['model'] == r['model']
        log = folder/'commands.jsonl'
        with log.open('xb') as f:
            records = play(api, rows, f, progress=True)
            os.fsync(f.fileno())
        result = dict(n=len(records), steps=sum(t['ride']['steps'] for t in records),
                      tape=put(folder/'rides.z', zlib.compress(pack(records), 6)),
                      commands=sha(take(log)), registration=digest, raw=sha(raw))
    assert api.snap.fingerprint(api.policy.net.state_dict()) == r['model']
    assert all(not p.requires_grad for p in api.policy.net.parameters()) and not api.policy.net.training
    result.update(arm=r['arm'], model=r['model'], loaded=api.loaded, elapsed=time.monotonic()-start)
    h = put(QA/f'{label}.json' if mode=='qa' else folder/'receipt.json', result)
    print(label, mode, result['n'], result['steps'], h, flush=True)


def main(mode, digest):
    assert mode in ('qa', 'issue') and shutil.disk_usage(OUT).free >= 3*2**30
    items = roster()
    for r in items:
        code_check(r)
        take(D/r['state'], r['state_sha256'])
    if mode == 'qa':
        assert digest == SELECTION
        safe(QA).mkdir()
        raw = b''
    else:
        anchor(digest)
        safe(PRIVATE).mkdir()
        for i, r in enumerate(items, 1):
            put(PRIVATE/f'M{i}.json', dict(rank=i, arm=r['arm'], model=r['model'], registration=digest))
        put(PRIVATE/'reserved.json', dict(time=now(), registration=digest, n=5))
        raw = take(D/TEST)
        rows = validate(raw)
        put(PRIVATE/'input.json', dict(raw=sha(raw), ordered=sha(pack([x['name'] for x in rows])),
                                       n=len(rows), sizes=Counter(x['family'] for x in rows)))
    receipts = []
    start = time.monotonic()
    env = os.environ.copy()
    for k in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONSTARTUP', 'PYTHONOPTIMIZE', 'PYTHONINSPECT'):
        env.pop(k, None)
    env.update(PROFILES)
    for i, r in enumerate(items,1):
        label = f'M{i}'
        print('begin', mode, label, r['arm'], now(), flush=True)
        args = [sys.executable, '-s', '-P', '-B', '-X', 'utf8', str(SCRIPT), 'child', str(i), mode, digest]
        subprocess.run(args, input=raw, env=env, check=True)
        p = QA/f'{label}.json' if mode=='qa' else PRIVATE/label/'receipt.json'
        b = take(p)
        result = json.loads(b)
        assert result['model'] == r['model'] and result['n'] == (35 if mode=='qa' else 100)
        receipts.append(sha(b))
    h = put((QA if mode=='qa' else PRIVATE)/'pass.json',
            dict(runner=sha(take(SCRIPT)), selection=SELECTION, digest=digest, evidence=receipts,
                 finish=now(), elapsed=time.monotonic()-start))
    print(mode, 'complete', h, flush=True)


if __name__ == '__main__':
    if not __debug__ or not sys.flags.dont_write_bytecode:
        raise RuntimeError('Use -B without -O')
    if len(sys.argv) == 5 and sys.argv[1] == 'child':
        worker(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    elif len(sys.argv) == 3 and sys.argv[1] in ('--qa','--issue'):
        main(sys.argv[1][2:], sys.argv[2])
    else:
        raise SystemExit('Expected --qa <selection sha256> or authorized --issue <registration sha256>')
