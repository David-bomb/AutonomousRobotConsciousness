"""E-0120. Offline verification. No imports from the simulator, no map reads or new actions."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import math
import os
import struct
import sys
import zlib

ROOT = Path(__file__).resolve().parent
P = ROOT/'private'
SELECTION = '7c88cb4d775892b11a20609c54d70b81cef062df3515ef66583c7d66c0dc8b18'


def sha(b):
    return hashlib.sha256(b).hexdigest()


def pack(o):
    return json.dumps(o, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()


def get(p, h=None):
    assert p.resolve() == p and p.is_relative_to(ROOT)
    assert all(not q.is_symlink() and not q.is_junction() for q in (p, *p.parents))
    b = p.read_bytes()
    assert h is None or h == sha(b), p
    return b


def obj(p, h=None):
    return json.loads(get(p, h))


def checked_rollout(folder, h, tag, model, input_sha, reg):
    start = obj(folder/'started.json')
    assert start['token'] == obj(P/(tag+'.json')) and start['raw'] == input_sha
    assert start['token'] == dict(rank=int(tag[1:]), arm=model['arm'],
                                  model=model['model'], registration=reg)
    receipt = obj(folder/'receipt.json', h)
    assert receipt['model'] == model['model'] and receipt['arm'] == model['arm']
    assert receipt['registration'] == reg and receipt['raw'] == input_sha
    assert receipt['n'] == 100
    tape = json.loads(zlib.decompress(get(folder/'rides.z', receipt['tape'])))
    commands = iter(get(folder/'commands.jsonl', receipt['commands']).splitlines())
    names = [e['name'] for e in tape]
    assert len(set(names)) == len(tape) == 100 and names == sorted(names)
    assert receipt['steps'] == sum(len(e['trace']) for e in tape)
    idx = list(range(len(tape)))
    t, ties, verified = 0, 0, 0
    while idx:
        t += 1
        for offset in range(0, len(idx), 32):
            active = idx[offset:offset+32]
            step, begin, ids, chosen = json.loads(next(commands))
            assert (step, begin, ids) == (t, offset, active)
            batch = sha(pack([step, begin, ids]))
            for slot, (i, action) in enumerate(zip(ids, chosen, strict=True)):
                e = tape[i]
                key, pos, obs, scores, move = e['trace'][t-1]
                assert key == batch and pos == slot and len(bytes.fromhex(obs)) == 32
                logits = struct.unpack('<8f', bytes.fromhex(scores))
                assert all(math.isfinite(z) for z in logits)
                assert move == action == logits.index(max(logits)) == int(e['ride']['commands'][t-1])
                ties += logits.count(max(logits)) > 1
                verified += 1
        idx = [i for i in idx if len(tape[i]['trace']) > t]
    assert next(commands, None) is None and verified == receipt['steps']
    counts, wins, trips = Counter(), set(), {}
    for z in tape:
        r = z['ride']
        n = r['steps']
        status = r['status']
        assert status in ('SUCCESS','EMPTY','BROKEN','LIMIT')
        assert r['success'] is (status == 'SUCCESS')
        assert 1 <= n == len(r['commands']) == len(z['trace']) <= z['limit']
        assert status != 'LIMIT' or n == z['limit']
        assert 0 <= r['bumps'] <= n and 0 <= r['repeats'] <= n-r['bumps']
        assert sum(int(x) >= 4 for x in r['commands']) == r['diagonal']
        assert Counter(s for _,s in r['services']) == Counter(F=r['refuels'], R=r['repairs'])
        assert all(1 <= i <= n for i, _ in r['services'])
        counts[status] += 1
        trips[z['name']] = z['family']
        if r['success']:
            wins.add(z['name'])
    families = Counter(trips.values())
    assert sorted(families.values()) == [10]*10
    assert sum(counts.values()) == 100 and counts['SUCCESS'] == len(wins)
    results = dict(label=tag, arm=model['arm'], dev=model['dev_metrics']['wins'],
                   success=len(wins), delta=len(wins)-model['dev_metrics']['wins'],
                   outcomes=dict(counts), steps=verified, max_ties=ties,
                   bumps=sum(z['ride']['bumps'] for z in tape),
                   served_wins=sum(bool(z['ride']['services']) and z['ride']['success'] for z in tape),
                   families={k:sum(trips[w]==k for w in wins) for k in sorted(families)},
                   command_sha=receipt['commands'], trace_sha=receipt['tape'], receipt_sha=h)
    return trips, wins, results


def main(reg, seal):
    registration = obj(ROOT/'registration.json', reg)
    assert registration['auditor'] == sha(get(Path(__file__).resolve()))
    assert registration['selection'] == SELECTION
    selected = obj(ROOT/'selection.json', SELECTION)
    assert registration['names'] == selected['selected']
    ledger = obj(P/'pass.json', seal)
    assert ledger['digest'] == reg and ledger['selection'] == SELECTION
    assert ledger['runner'] == registration['runner'] == sha(get(ROOT/'owner_eval.py'))
    assert len(ledger['evidence']) == 5
    assert obj(P/'reserved.json')['registration'] == reg
    data = obj(P/'input.json')
    assert data['n'] == 100
    common = None
    won, rows = [], []
    for i, h in enumerate(ledger['evidence']):
        tag = f'M{i+1}'
        model = selected['records'][i]
        assert model['arm'] == selected['selected'][i]
        trips, wins, row = checked_rollout(P/tag, h, tag, model, data['raw'], reg)
        assert Counter(trips.values()) == data['sizes']
        assert sha(pack(list(trips))) == data['ordered']
        if common is not None:
            assert trips == common
        common = trips
        won.append(wins)
        rows.append(row)
    for i, row in enumerate(rows):
        row['unique'] = len(won[i] - set.union(*(s for k,s in enumerate(won) if k != i)))
    result = dict(experiment='E-0120', registration=reg, digest=seal, selection=SELECTION,
                  raw_sha256=data['raw'], maps=100, rides=500, verified_steps=sum(r['steps']for r in rows),
                  all_success=len(set.intersection(*won)), any_success=len(set.union(*won)),
                  all_failed=100-len(set.union(*won)),
                  success_overlap=[[len(a & b) for b in won] for a in won],
                  elapsed=ledger['elapsed'], models=rows)
    b = pack(result)
    p = ROOT/'summary.json'
    with p.open('xb') as f:
        assert f.write(b) == len(b)
        f.flush()
        os.fsync(f.fileno())
    assert get(p) == b
    print('summary.json', sha(b), result['verified_steps'], [r['success'] for r in rows])


if __name__ == '__main__':
    if not __debug__ or len(sys.argv) != 3:
        raise SystemExit('Specify registration and sealed measurement SHA-256 with checks enabled')
    main(*sys.argv[1:])
