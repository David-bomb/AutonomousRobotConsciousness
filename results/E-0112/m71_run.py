"""Audited M-04: serial subjects. Each process owns only its branch. No development assessment."""
import os
import json
import queue
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import patch
import uuid
from scope112 import X, D, digest, name, pack, read, require, sha, utc
import m71_archive as archive
from m71_boundary import Guard, Paused, checked_path, exclusive, point, signal, present, safe_dir, read_generation

BASE = archive.BASE
CUT = archive.CONT
SEEDS = archive.SEEDS
REG = BASE / 'registered.json'
HISTORY = BASE / 'attempts'
ENTRY = Path(__file__).resolve()


def allowed(key, member=None):
    require(digest(REG) == key, 'controller registration')
    cfg = read(REG)
    require(cfg['order'] == list(SEEDS) and cfg['trainer'] == archive.PIN[CUT / 'registration.json']
            and cfg['trainer'] == digest(CUT / 'registration.json')
            and cfg['driver'] == digest(ENTRY)
            and cfg['assessment'] == digest(archive.MEAS / 'verified.json'), 'different registration')
    if member is None:
        archive.confirm(cfg['seal'], True)
    else:
        require(member in SEEDS and digest(archive.VAULT / 'seal.json') == cfg['seal'], 'participant')
        seal = read(archive.VAULT / 'seal.json')
        manifest = archive.VAULT / 'manifest.json'
        require(digest(manifest) == seal['manifest'], 'manifest')
        for k, h in read(manifest)['files'].items():
            f = D / k
            if (f.suffix == '.py' or f.is_relative_to(archive.ROOTS / member)
                    or k in cfg['common']):
                archive.allow(f)
                require(digest(f) == h, 'child input ' + k)
    for f, h in cfg['scripts'].items():
        path = D / f
        require(path.parent == X and path.name.startswith('m71_') and digest(path) == h, 'control code')
    for f, h in cfg['tests'].items():
        p = D / f
        require(p.is_relative_to(BASE / 'tests') and p.resolve() == p and digest(p) == h, 'tests')
    return cfg


def live_plan(mode, key):
    # No mutable lock to clean up. The first unfinished attempt always blocks the next.
    checked_path(HISTORY).mkdir(exist_ok=True, parents=True)
    safe_dir(HISTORY)
    places = sorted(HISTORY.iterdir())
    previous = {}
    last = None
    for i, p in enumerate(places, 1):
        safe_dir(p)
        require(p.name == f'{i:04}' and (p / 'paused.json').is_file()
                and not present(p / 'completed.json') and not present(p / 'failed.json'),
                'unfinished, completed or failed attempt')
        before, done = read(checked_path(p / 'request.json')), read(checked_path(p / 'paused.json'))
        require(before['controller'] == key and before['previous'] == previous and before['previous_pause'] == last
                and done['request'] == digest(p / 'request.json')
                and done['attempt'] == before['attempt'] and done['members'].keys() == set(SEEDS),
                'pause receipt')
        for n, rec in done['members'].items():
            ticket = checked_path(p / (n + '-admit.json'))
            place = point(CUT / n, before['attempt'])
            if present(ticket):
                permit = dict(subject=n, request=done['request'])
                entry = read(checked_path(place / 'start.json'))
                require(read(ticket) == permit and all(entry[k] == v for k, v in permit.items())
                        and rec['attempt'] == before['attempt'] and rec['start'] == digest(place / 'start.json')
                        and status(n, rec) in ('paused', 'done'), 'bad earlier participant')
            else:
                require(rec == previous.get(n) and not present(place / 'start.json')
                        and not present(place / 'result.json'), 'changed inherited status')
        previous, last = done['members'], digest(p / 'paused.json')
    require((not places and mode == 'start') or (places and mode == 'resume'), 'wrong continuation mode')
    require(not present(CUT / 'frozen.json') and not present(CUT / 'verified.json'), 'already frozen')
    for n in SEEDS:
        checked_path(CUT / n)
        member = previous.get(n)
        if member is None:
            require(not present(CUT / n) or all(f.name == 'control' for f in (CUT / n).iterdir()),
                    'unexpected participant materials')
        else:
            require((status(n, member) == 'done') == present(CUT / n / 'done.json'), 'unexpected done')
    attempt = uuid.uuid4().hex
    p = HISTORY / f'{len(places) + 1:04}'
    p.mkdir(exist_ok=False)
    request = dict(attempt=attempt, controller=key, order=list(SEEDS), time=utc(),
                   previous=previous, previous_pause=last, parent_pid=os.getpid())
    exclusive(p / 'request.json', request)
    return p, request


def status(n, rec):
    p = checked_path(point(CUT / n, rec['attempt']) / 'result.json')
    require(digest(p) == rec['result'], 'child receipt ' + n)
    result = read(p)
    require(result['attempt'] == rec['attempt'] and result['root'] == name(CUT / n), 'owner')
    return result['kind']


def prior(n, rec):
    if rec is None:
        return []
    require(status(n, rec) == 'paused', 'cannot restart completed member')
    return read(point(CUT / n, rec['attempt']) / 'result.json')['confirmed']


def controller_pause(idx, attempt):
    # The parent flag prevents launch of an unstarted member. Per-member requests are
    # in its own readable subtree, including a member booting concurrently with this call.
    require(len(idx) == 4 and idx.isdecimal(), 'attempt number')
    p = HISTORY / idx
    record = read(p / 'request.json')
    require(record['attempt'] == attempt and not any(present(p / f) for f in
            ('completed.json', 'paused.json', 'failed.json')), 'inactive attempt')
    signal_record = dict(attempt=attempt, request=digest(p / 'request.json'))
    for path in [p, *(point(CUT / n, attempt) for n in SEEDS)]:
        q = path / 'PAUSE.json'
        if not present(q):
            exclusive(q, signal_record)
        require(read(q) == signal_record, 'conflicting pause')
    print('requested', idx, attempt, flush=True)


def child(n, idx, key, request_sha):
    require(n in SEEDS and len(idx) == 4 and idx.isdecimal(), 'child arguments')
    p = checked_path(HISTORY / idx)
    require(digest(p / 'request.json') == request_sha, 'child start binding')
    params = read(p / 'request.json')
    require(params['controller'] == key and not any(present(p / k) for k in
            ('completed.json', 'paused.json', 'failed.json')), 'child entry')
    root = CUT / n
    attempt = params['attempt']
    where = point(root, attempt)
    permit = read(p / (n + '-admit.json'))
    require(permit == dict(subject=n, request=request_sha), 'no ticket')
    exclusive(where / 'start.json', dict(**permit, pid=os.getpid(), at=utc()))
    allowed(key, n)
    import resumedmeasure112 as m
    import restorelinks112
    import linkedparams112
    cut = m.seed.cut
    require(cut.OUT == CUT and cut.driver.block is cut.stream.block, 'training entry')
    program = read(CUT / 'registration.json')['spec']['program']
    require(not program['dev'] and program['order'] == cut.MODELS, 'prohibited measurement')
    previous = prior(n, params['previous'].get(n))
    def ask(i, tag, prev):
        return handshake(dict(subject=n, request=request_sha, attempt=attempt, index=i, tag=tag, previous=prev))
    guard = Guard(cut.driver, root, attempt, program, previous, ask)
    require(len(guard.order) == 13, 'wrong number of checkpoints')
    kind = 'done'
    restored = []
    try:
        guard.stop()
        with linkedparams112.install(), restorelinks112.install(restored), patch.object(cut.driver, 'block', guard.block):
            m.seed.dispatch('one', 'cut', int(n))
    except Paused:
        kind = 'paused'
    result = guard.status(kind)
    require(restored == [x['key'] for x in guard.trace if x['reused']], 'unaccounted restoration')
    result['restores'] = restored
    if kind == 'done':
        result['done'] = digest(root / 'done.json')
    exclusive(where / 'result.json', result)


PREFIX = b'@M71 '


def handshake(request, timeout=90):
    """Only the parent may release the next block. EOF and lost acknowledgements stop the process."""
    messages = queue.Queue()
    def receive():
        try:
            data = os.read(sys.stdin.fileno(), 128)
        except OSError:
            data = b''
        messages.put(data)
    try:
        sys.stdout.buffer.write(PREFIX + pack(request) + b'\n')
        sys.stdout.buffer.flush()
        threading.Thread(target=receive, daemon=True).start()
        reply = messages.get(timeout=timeout)
        return reply.strip() == sha(pack(request)).encode()
    except (OSError, queue.Empty):
        return False


def dialogue(process, out, n, identity, attempt, requested):
    program = read(CUT / 'registration.json')['spec']['program']
    order = [m + '-' + str(c['budget']) for m in program['order'] for c in program['programs'][m]]
    index = 0
    for line in process.stdout:
        out.write(line)
        out.flush()
        if line.startswith(PREFIX):
            question = json.loads(line[len(PREFIX):])
            require(index < len(order), 'too many requests')
            prev = (read(checked_path(CUT / n / 'sync/A' / (order[index-1] + '.json')))['key']
                    if index else None)
            require(question == dict(subject=n, request=identity, attempt=attempt,
                                    index=index, tag=order[index], previous=prev), 'wrong authorization')
            answer = b'PAUSE' if requested() else sha(pack(question)).encode()
            process.stdin.write(answer + b'\n')
            process.stdin.flush()
            index += 1


def close_one(cut, n, member):
    import cutmeasure112 as check
    require(status(n, member) == 'done', 'uncompleted source')
    root = CUT / n
    last = read(point(root, member['attempt']) / 'result.json')
    require(last['done'] == digest(root / 'done.json'), 'changed done')
    for rec in last['confirmed']:
        require(read_generation(cut.driver, root, rec['tag']) == rec, 'changed block')
    spec = read(CUT / 'registration.json')['spec']
    home = archive.ROOTS
    source = cut.attach(home, int(n), spec['master'])
    maps, donors, basis = cut.derived(source, int(n), spec['master'])
    initial = cut.driver.initial_weights(donors['grpo'][1])
    require(basis['B12'] == read(source / 'sync/A/B12.json') and initial == basis['B12']['weights'],
            'B12 binding')
    cfg = read(root / 'registration.json')
    done = read(root / 'done.json')
    require(cfg == dict(master=digest(CUT / 'registration.json'), basis=basis, program=spec['program'])
            and done['registration'] == digest(root / 'registration.json')
            and done['reads'] == digest(root / 'reads.json')
            and set(done['outputs']) == set(cut.MODELS), 'output binding')
    native = read(cut.ID_FILE)['native']
    tags = []
    for code in cut.MODELS:
        checked = check.check_branch(cut, root, done, basis, maps, initial, code,
                                     spec['program']['programs'][code], native)
        tags.extend(x['stage'] for x in checked)
    require(len(tags) == 13 and tags == [r['tag'] for r in last['confirmed']], 'missing checkpoints')
    return last['done']


def run(mode, key):
    allowed(key)
    p, params = live_plan(mode, key)
    identity = digest(p / 'request.json')
    attempt = params['attempt']
    print(utc(), 'attempt', p.name, attempt, flush=True)
    members = {n: params['previous'].get(n) for n in SEEDS}
    def requested():
        return present(p / 'PAUSE.json') or any(signal(CUT / n, attempt) for n in SEEDS)
    def receipt(kind, **kw):
        return exclusive(p / (kind + '.json'), dict(time=utc(), request=identity, members=members,
                                                     attempt=attempt, **kw))
    try:
        for n in SEEDS:
            if requested():
                break
            if members[n] and status(n, members[n]) == 'done':
                continue
            exclusive(p / (n + '-admit.json'), dict(subject=n, request=identity))
            args = [sys.executable, '-B', '-u', '-X', 'utf8', str(ENTRY), 'child', n, p.name, key, identity]
            with (p / (n + '.log')).open('xb') as out:
                with subprocess.Popen(args, stdout=subprocess.PIPE, stdin=subprocess.PIPE, stderr=subprocess.STDOUT) as job:
                    try:
                        dialogue(job, out, n, identity, attempt, requested)
                    finally:
                        job.stdin.close()
                    code = job.wait()
            require(code == 0, 'worker failed ' + n + ' rc=' + str(code))
            result = point(CUT / n, attempt) / 'result.json'
            members[n] = dict(attempt=attempt, result=digest(result), start=digest(result.parent / 'start.json'))
            state = status(n, members[n])
            require(state == 'done' or (state == 'paused' and requested()), 'unexpected child status')
            print(utc(), n, state, flush=True)
        if requested():
            print('paused', receipt('paused'), flush=True)
            return
        allowed(key)
        import resumedmeasure112 as m
        cut = m.seed.cut
        cut.driver.setup()
        _, master, spec = cut.config()
        require(master == archive.PIN[CUT / 'registration.json'] and spec['seeds'] == [96101, 96102], 'cut')
        outputs = {n: close_one(cut, n, members[n]) for n in SEEDS}
        if requested():
            print('paused', receipt('paused'), flush=True)
            return
        h = exclusive(CUT / 'frozen.json', dict(master=master, outputs=outputs))
        print('complete', receipt('completed', frozen=h), 'frozen', h, flush=True)
    except Exception as exc:
        receipt('failed', error=repr(exc))
        raise


if __name__ == '__main__':
    command, *args = sys.argv[1:]
    if command == 'child':
        child(*args)
    elif command == 'request':
        controller_pause(*args)
    else:
        require(command in ('start', 'resume') and len(args) == 1, 'mode')
        run(command, *args)
