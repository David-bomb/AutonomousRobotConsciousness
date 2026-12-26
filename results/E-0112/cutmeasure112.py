"""M-68. Validate both frozen D25/R2 pairs before any of the four dev reservations.

A roots *assessment* receipt and a separately recorded cut freeze are required.
The original registered programs and their immutable source hashes stay unchanged.
"""
import json
import re
import sys
from pathlib import Path
from scope112 import D, X, digest, name, pack, read, require, sha

ENTRY = Path(__file__)
BASE = X / 'checks/cut-assessment' / digest(ENTRY)[:10]
GUARD = BASE / 'registration.json'
FINISH = BASE / 'verified.json'
ROOT_TOOL = 'bbc790111daa6e1eecde324da7304f8c784fa2bf17418b43594aa768ad9262fb'
BOUNDARY = '3abcd337910fcac91b66e414ba8e5fa724294cbd414a23d115116b174a210f17'
COHORT = 'ff93a66fbb13bc77dd175f8439d8b95687d3139add58581fb08bf944f20e7230'
SEEDS = (96101, 96102)
D25 = (65536, 131072)
R2 = tuple(range(65536, 720897, 65536))


def check_branch(cut, root, done, basis, maps, initial, code, rules, native):
    """The two siblings start with separate empty tapes at the same B12."""
    driver = cut.driver
    budgets = D25 if code == cut.FIRST else R2
    require(tuple(r['budget'] for r in rules) == budgets, 'command thresholds')
    report = done['outputs'][code]
    require(report == read(root / 'A/reports' / (code + '.json')), 'branch report')
    _, tasks = driver.configure(rules[0], maps, None)
    task_hash = sha(pack(tasks))
    parent, last, start = basis['B12']['key'], b'', 0
    results = []
    for cfg, item in zip(rules, report, strict=True):
        n = cfg['budget']
        tag = driver.tag(code, n)
        folder = root / 'A' / tag
        contract = read(folder / 'contract.json')
        # "groups" describes the tape format. The stopping threshold is in commands.
        expected = dict(registration=done['registration'], parent=parent, branch=tag,
                        seed=95002, width=4, budget=n, unit='groups', codec='zlib',
                        prefix=sha(last), tasks=task_hash, config=cfg)
        require(all(contract[k] == v for k, v in expected.items()), 'wrong contract ' + tag)
        opts = contract['options']
        require(opts['initial'] == initial and opts['origin'] == 'grpo' and
                opts['selection'] == sha(pack(None)), 'wrong B12 or selection ' + tag)
        meta, state, tape, details = driver.obtain(folder, contract)
        receipt = driver.receipt(meta)
        require(meta['identity'] == contract and tape.startswith(last) and
                receipt == read(root / 'sync/A' / (tag + '.json')), 'broken chain ' + tag)
        rows = [json.loads(line) for line in tape.splitlines()]
        end = meta['end']
        require(end == state['counters'] and len(rows) == state['queue']['i'] == end['groups']
                and start < len(rows) and len(rows) >= 2 and
                rows[-2]['commands'] < n <= rows[-1]['commands'] == end['commands'] and
                rows[-1]['updates'] == end['updates'] and rows[-1]['group'] == len(rows),
                'command crossing or queue ' + tag)
        require(item == dict(stage=tag, key=meta['semantic'], commands=end['commands'],
                             groups=end['groups'], updates=end['updates']) and
                details['stats'] == cut.stream.stats_of(rows[start:]), 'work ' + tag)
        result = dict(stage=tag, receipt=receipt, state=meta['state'], end=end)
        if code == cut.SECOND:
            result['coverage'] = cut.coverage.trace(rows, native)
        results.append(result)
        parent, last, start = meta['semantic'], tape, len(rows)
    return results


def inspect_pair(cut, subjects, frozen_hash):
    home, reg, spec = cut.config()
    require(reg == BOUNDARY and tuple(spec['seeds']) == SEEDS and tuple(spec['measure']) == D25
            and set(subjects) == set(map(str, SEEDS)), 'different cohort')
    program = spec['program']
    order = [cut.FIRST, cut.SECOND]
    require(program['order'] == order and set(program['programs']) == set(order)
            and not program['dev'], 'unregistered programs')
    frozen = cut.OUT / 'frozen.json'
    require(digest(frozen) == frozen_hash, 'freeze changed')
    expected = {str(n): digest(cut.OUT / str(n) / 'done.json') for n in SEEDS}
    require(read(frozen) == dict(master=reg, outputs=expected), 'incomplete pair')
    native = read(cut.ID_FILE)['native']
    results, targets = {}, {}
    for seed in SEEDS:
        n = str(seed)
        root = cut.OUT / n
        prior = cut.attach(home, seed, spec['master'])
        maps, donors, basis = cut.derived(prior, seed, spec['master'])
        proof = subjects[n]
        require(basis['seed'] == seed and basis['subject'] == proof['done'] and
                basis['B12'] == proof['states']['B12']['receipt'] and
                donors['grpo'][0] == basis['B12']['key'], 'unconfirmed B12 ' + n)
        initial = cut.driver.initial_weights(donors['grpo'][1])
        require(initial == basis['B12']['weights'], 'wrong donor weights ' + n)
        trace = read(prior / 'observed.json')
        require(trace['master'] == spec['master'] and trace['record']['frozen'] == proof['done']
                and set(trace['scores']) == {f'B{i:02}' for i in range(1, 13)}
                and trace['scores']['B12']['weights'] == initial and
                isinstance(trace['record']['pilot']['gate']['gate'], bool), 'missing roots ' + n)
        registration = root / 'registration.json'
        done = read(root / 'done.json')
        require(read(registration) == dict(master=reg, basis=basis, program=program) and
                digest(registration) == done['registration'] and digest(root / 'reads.json') == done['reads']
                and set(done['outputs']) == set(order), 'cut provenance ' + n)
        pair = results[n] = {}
        for code in order:
            pair[code] = check_branch(cut, root, done, basis, maps, initial, code,
                                      program['programs'][code], native)
        for budget, row in zip(D25, pair[cut.FIRST], strict=True):
            token = name(root / f'D25-{budget}/dev-start.json')
            targets[token] = row['receipt']['weights']
    require(len(targets) == 4, 'four distinct requests')
    return results, targets


def snapshot(m, cut):
    # Exclude only the new assessment outputs. All training generations are read-only.
    files = [ENTRY, m.ENTRY, m.FINISH, m.training.FINISH, cut.OUT / 'frozen.json',
             cut.OUT / 'registration.json', cut.ID_FILE]
    trees = [m.ROOT]
    for seed in SEEDS:
        root = cut.OUT / str(seed)
        files.extend(root / f for f in ('registration.json', 'done.json', 'reads.json'))
        trees.extend((root / 'A', root / 'sync'))
    hashes = {name(p): m.checked(p) for p in files}
    for path in trees:
        hashes.update(m.training.frozen_tree(path))
    return sha(pack(hashes))


def command(m, ctx, ready):
    # This is one new invocation. Recovery of the old low5 claims belongs to roots only.
    entries = list(m.g.archived(ctx))
    require(len(entries) == 1, 'expected one cut report')
    path, row = entries[0]
    expected = ctx['key'] + '-' + sha(row['started'].encode())[:14] + '.json'
    require(path == m.runner.BASE / 'attempts' / expected and row['started'] <= row['completed']
            and row == dict(authority=ctx['authority'], key=ctx['key'], claims=ready,
                            started=row['started'], completed=row['completed']), 'wrong cut command')
    return entries, {name(path): m.checked(path, sha(pack(row)))}


def run(m, roots_hash, frozen_hash):
    require(all(re.fullmatch('[0-9a-f]{64}', h) for h in (roots_hash, frozen_hash)), 'two SHA-256 required')
    cut = m.seed.cut
    m.checked(m.ENTRY, ROOT_TOOL)
    m.checked(m.FINISH, roots_hash)
    m.checked(cut.OUT / 'frozen.json', frozen_hash)
    m.s.early.setup()
    origin = snapshot(m, cut)
    authority = m.runner.validate()
    roots = read(m.FINISH)
    require(sha(pack(m.result(roots['address']))) == roots_hash, 'roots assessment not confirmed')
    subjects = m.training_receipt(m.TRAINED)['subjects']
    results, targets = inspect_pair(cut, subjects, frozen_hash)
    where, owner = m.seed.label('cut')
    require(where == cut.OUT and owner == dict(cohort=COHORT, protocol='cut', registration=BOUNDARY),
            'wrong cut owner')
    panel = m.seed.panel()
    requests = {k: m.once.key((D / k).parent, owner, w, panel) for k, w in targets.items()}
    plan = dict(roots=roots_hash, frozen=frozen_hash, inputs=origin, authority=authority,
                subjects=results, order=list(requests), requests=requests)
    ctx = dict(authority=authority, guard=sha(pack(plan)), key='seedguard112-measure-cut', targets=set(requests))
    outputs = [cut.OUT / 'verified.json', m.seed.BASE / 'cut.json', m.ct.BASE / 'cut.json',
               m.worker.ic.BASE / 'cut.json', m.worker.ic.BASE / 'recovered/cut.json', FINISH]
    hints = {k: outputs for k in requests}
    m.training.no_command(ctx['key'])
    m.missing(GUARD, *outputs)
    for n in SEEDS:
        root = cut.OUT / str(n)
        m.missing(root / 'observed.json', root / 'paired.json', root / 'coverage')
    require(m.g.prepare(m.once, ctx, hints) == {}, 'prior cut assignment')

    def unchanged():
        require(snapshot(m, cut) == origin and m.runner.validate() == authority, 'inputs changed')
        m.branch_source(m.training_receipt(m.TRAINED)['command'], authority)

    unchanged()
    require(m.training.once_only(GUARD, plan) == ctx['guard'], 'wrong cut plan')
    issued = []

    def send(path, request, context):
        index = len(issued)
        require(context is ctx and index < 4 and name(path) == plan['order'][index]
                and request == requests[name(path)], 'wrong order, actor or panel')
        m.checked(GUARD, ctx['guard'])
        unchanged()
        m.g.publish(path, request, ctx)
        issued.append(name(path))

    with m.g.install(m.once, ctx, {}, emit=send):
        m.runner.invoke('seedguard112', ['measure', 'cut'])
    require(issued == plan['order'], 'incomplete cut')
    unchanged()
    for n, pair in results.items():
        for budget, row in zip(R2, pair[cut.SECOND], strict=True):
            require(read(cut.OUT / n / f'coverage/{budget}.json') == row['coverage'], 'coverage changed')
    ready = m.g.prepare(m.once, ctx, hints)
    require(ready == {k: sha(pack(req)) for k, req in requests.items()}, 'unconfirmed cut')
    entries, sources = command(m, ctx, ready)
    m.seed.validate('cut')
    group = (ctx, entries, ready, {k: m.g.booking(D / k) for k in ready})
    m.worker.ic.confirm('cut', [group])
    unchanged()
    require(command(m, ctx, ready)[1] == sources, 'cut command changed')
    publications = {k: m.ct.publication(k, h) for k, h in ready.items()}
    declaration, award = read(outputs[2]), read(outputs[3])
    require(declaration == dict(name='cut', sources=sources, registration=authority,
                                script=m.checked(m.ct.ENTRY), count=4, claims=publications),
            'wrong cut receipts')
    require(award['supplemental'] is False and award['location'] == name(m.ct.BASE)
            and award['declaration'] == m.checked(outputs[2]) and award['count'] == 4
            and set(award['groups']) == {ctx['key']}, 'wrong cut evidence')
    signed = award['groups'][ctx['key']]
    require(signed['guard'] == ctx['guard'] and signed['commands'] == sources
            and signed['claims'] == signed['reported'] == ready and not signed['restored'],
            'different or restored claims')
    accepted = read(outputs[1])
    index = {name((D / k).parent): dict(marker=p['release'], score=read((D / k).parent / 'score.json'))
             for k, p in publications.items()}
    require(accepted == dict(master=owner, measurements=index, teachers={}, summary=m.checked(outputs[0])),
            'different measurement set')
    return m.training.once_only(FINISH, dict(plan=m.checked(GUARD, ctx['guard']), commands=sources,
        summary=m.checked(outputs[0]), accepted=m.checked(outputs[1]), evidence=m.checked(outputs[3])))


if __name__ == '__main__':
    require(len(sys.argv) == 3, 'expected roots assessment SHA-256 and cut freeze SHA-256')
    import resumedmeasure112
    print(name(BASE), run(resumedmeasure112, *sys.argv[1:]))
