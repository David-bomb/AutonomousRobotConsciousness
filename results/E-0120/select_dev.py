"""E-0120. Фиксация пятёрки строго по сохранённым выдачам dev. Карты не читаются."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import sys

OUT = Path(__file__).resolve().parent
D = OUT.parents[1]
DEV = "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
CANDIDATES = [
    [114,1,"i-ordered","r009","1c586c36589ffed7c3743c85132918c05f8a57d171fc771870c7d92244c877cb","0774e802641b4ba88a8e01002ab9e453"],
    [114,2,"k-pair","r014","54f5a8d34ea68ab8834edbe6221e63e7fbbf0a0bcd8564b6d4f993dab8474ea8","e743e3292bfe4857adf667737136e230"],
    [115,2,"uniform8","r009","7ae2830951203121b59532493721758ec892a088784cd7fdbc16c955a1e8b04b","33922401ad9b4989a3423e94b3d1a652"],
    [116,1,"fresh8","r014","1d42fe1b03cc3af3a89240a0b70ba3d9f6268c9397ff0934b0005a92354a830e","8b9acfc0ecac42a1a8016b4966cbc0e0"],
    [116,3,"slow8","r014","575d537b1898716465c2b8b79cf2f91b0209949981426c1b67fa7c3bf91fdf7b","820facc4e5a9494297ab83c4ef1a264f"],
    [117,1,"base-m","r025","4cefbd332719d823ce84e30f19ca4c21e5f2daf52a26c14555edeb4387d45b52","9a267f6d672b46988f9cae13f01d68f2"],
    [118,2,"family-ce","r025","a8112c5c2859ecdab82a9af17b4ddd97a44ba4159a0ce820f11680b518382b3b","16d2e736bbaa4782b98926c87caf11da"],
    [118,3,"tail-post","r025","8081d807b10297857d3005dcfc7f64e5715451bc035e55f4da8d5b8e5e6a0681","beec3efeb26448f380ae26decd234ff1"],
]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(p, digest=None):
    assert p.is_relative_to(D) and p.resolve() == p and '..' not in p.parts
    assert all(not x.is_symlink() and not x.is_junction() for x in (p, *p.parents))
    raw = p.read_bytes()
    assert digest is None or sha(raw) == digest, p
    return raw


def packed(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()


def commands(log):
    routes = [''] * 100
    step, pos, last = 0, 0, -1
    for line in log.splitlines():
        t, offset, ids, chosen = json.loads(line)
        if t != step:
            assert t == step + 1 and (step != 1 or pos == 100)
            step, pos, last = t, 0, -1
        assert pos == offset and pos % 32 == 0
        assert 0 < len(ids) == len(chosen) <= 32
        for i, a in zip(ids, chosen, strict=True):
            assert last < i < 100 and len(routes[i]) == t-1 and 0 <= a < 8
            routes[i] += str(a)
            last = i
        pos += len(ids)
    assert all(routes)
    return sum(map(len, routes)), sha(packed(routes))


def extract(i, window, arm, rev, receipt_sha, attempt):
    A = D / f'results/E-{i:04d}/exec/alpha'
    w = f'w{window}'
    dev = A / 'dev' / w
    receipt = json.loads(read(dev/'receipt.json', receipt_sha))
    lock = json.loads(read(dev/'lock.json', receipt['token']))
    slate = json.loads(read(A/'slates'/f'{w}.json', lock['slate']))
    nom = json.loads(read(A/'gates'/f'nomination-{window}'/'0001.json', lock['probe']))
    sel = slate['selected']
    gate = json.loads(read(A/'gates'/arm/f"{sel['index']:04d}.json", lock['gate']))
    run = A / 'runs' / arm
    path = run / 'attempts' / attempt
    meta = json.loads(read(path/'meta.json', sel['meta']))
    commit = json.loads(read(path/'COMMIT'))
    read(run/'registration.json', sel['registration'])
    assert commit == dict(index=sel['index'], meta=sel['meta'])
    assert all(entry['arm'] == arm and entry['model'] == sel['model']
               for entry in (receipt, lock, nom, sel, gate))
    assert gate['verdict'] == nom['verdict'] == 'pass'
    assert nom.get('nominate', True) and nom['slate'] == lock['slate']
    assert nom['gate'] == sel['gate'] == lock['gate'] and gate['meta'] == sel['meta']
    assert receipt['window'] == lock['window'] == nom['window'] == window
    assert receipt['architecture'] == lock['architecture'] == sel['architecture']
    assert nom['code'] == lock['code'] and gate['code'] == sel['code'] == lock['source']
    assert gate['registration'] == sel['registration'] == meta['registration']
    assert gate['index'] == meta['index'] == sel['index']
    assert gate.get('files', meta['files']) == meta['files']
    assert meta['parts']['model'] == sel['model']
    assert receipt['dev'] == lock['dev'] == DEV
    assert lock['batch'] == 32 and lock['pad'] == 'first' and lock['reference'] == '-'
    assert receipt['verified'] is False
    pinpath = A / 'code' / rev / 'pin.json'
    pin = json.loads(read(pinpath, lock['code']))
    assert pin['rev'] == rev
    f = path/'state.pt'
    state = meta['files']['state.pt']
    read(f, state)
    n, routes = commands(read(dev/'commands.jsonl', receipt['commands']))
    m = receipt['metrics']
    assert m['n'] == sum(m['status'].values()) == 100
    assert m['status']['SUCCESS'] == m['wins'] and m['steps'] == n
    return dict(exp=f'E-{i:04d}', arm=arm, window=window, architecture=sel['architecture'],
                model=sel['model'], effective=lock.get('effective', [sel['architecture'], sel['model']]),
                state=f.relative_to(D).as_posix(), state_sha256=state, meta=sel['meta'],
                gate=lock['gate'], nomination=lock['probe'], registration=sel['registration'],
                receipt=receipt_sha, command_file=receipt['commands'], routes=routes,
                dev_metrics=m, rank_reward=round(m['reward'], 12), profile=lock['profile'],
                code=pinpath.parent.relative_to(D).as_posix(), pin=lock['code'], source=lock['source'])


def main():
    if not __debug__ or not sys.flags.dont_write_bytecode:
        raise RuntimeError('Use -B without -O')
    records = sorted((extract(*c) for c in CANDIDATES),
                     key=lambda x: (-x['dev_metrics']['wins'], -x['rank_reward'],
                                    x['dev_metrics']['bumps'], x['dev_metrics']['steps'], x['state']))
    models, traces, selected = set(), set(), []
    for r in records:
        k = tuple(r['effective'])
        if k not in models and r['routes'] not in traces:
            models.add(k)
            traces.add(r['routes'])
            if len(selected) < 5:
                selected.append(r['arm'])
    assert len(models) == len(traces) == len(records) == 8
    assert len(selected) == 5 and all(r['profile'] == records[0]['profile'] for r in records)
    for r in records:
        print(r['arm'], r['dev_metrics']['wins'], r['rank_reward'], r['state_sha256'][:16])
    record = dict(experiment='E-0120', date_utc=datetime.datetime.now(datetime.UTC).isoformat(),
                  sha256_script=sha(read(Path(__file__).resolve())), dev_sha256=DEV,
                  rule=['-wins','-round(sum_reward,12)','bumps','steps','ascii_path'],
                  dedup=['effective','routes'], records=records, selected=selected)
    data = packed(record)
    p = OUT/'selection.json'
    with p.open('xb') as f:
        assert f.write(data) == len(data)
        f.flush()
        os.fsync(f.fileno())
    print('selection.json', sha(read(p, sha(data))))


if __name__ == '__main__':
    main()
