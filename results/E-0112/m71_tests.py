"""Short training-only controls in independent folders. Never dispatch live measurements."""
import copy
import io
import json
import os
import subprocess
from pathlib import Path
import shutil
import sys
import uuid
from types import SimpleNamespace
from unittest.mock import patch
import m71_archive as archive
import m71_run as run
from m71_boundary import Guard, Paused, checked_path, exclusive, point, read_generation
from scope112 import X, digest, name, pack, read, require, save, sha

ENTRY = Path(__file__).resolve()
FILES = [X / ('m71_' + s + '.py') for s in ('tests','boundary','run','archive')]
SEAL = 'c7f8113cb4fc29b3b70d1cc226c9d380e44d00984e4e69b309b5f17c1c51fdbf'


def scripts():
    return {name(f): digest(f) for f in FILES}


def settings():
    spec = read(archive.CONT / 'registration.json')['spec']
    p = spec['program']
    programs = {k: [dict(c, budget=b) for b,c in zip((1,2048),p['programs'][k][:2],strict=True)]
                for k in p['order']}
    return dict(scripts=scripts(), experiment='M-71 tests only', seal=SEAL, subject=96101,
                program=dict(order=p['order'], programs=programs, dev=[]),
                device=spec['device'], trials=['continuous','pause D25 before sync, R2 after state.pt; resume each'],
                basis=archive.PIN[archive.CONT / 'registration.json'])


def rejected(action):
    try:
        action()
    except (ValueError, OSError, KeyError):
        return True
    raise AssertionError('incorrectly accepted')


def tests(home, config):
    import resumedmeasure112 as m
    import restorelinks112 as restore
    import linkedparams112 as link
    cut = m.seed.cut
    driver = cut.driver
    driver.setup()
    require(driver.profile(driver.torch) == config['device'], 'device')
    # Only B12 of 96101 is used. No historical or new development evaluation.
    maps, origins, basis = cut.derived(archive.ROOTS / '96101',96101)
    require(basis['B12'] == read(archive.ROOTS / '96101/sync/A/B12.json'), 'B12')
    driver.custom_recent()
    program = config['program']
    add = dict(registration=sha(pack(config)), basis=basis, program=program)
    registered = save(home / 'identity.json', add)
    first, second = program['order']
    orders = [driver.tag(k,b['budget'])for k in program['order']for b in program['programs'][k]]
    cases = {}
    def rollout(label, effect, previous=None):
        root = home / label
        root.mkdir(exist_ok=True)
        attempt = uuid.uuid4().hex
        passed = []
        def permit(i, tag, prior):
            passed.append((i,tag,prior))
            return not (effect == 'lost' or effect == 'between' and i == 2)
        guard = Guard(driver, root, attempt, program, copy.deepcopy(previous or []), permit)
        def stop():
            exclusive(point(root, attempt) / 'PAUSE.json', dict(attempt=attempt))
        import engine112
        original_save = engine112.save
        def interrupt_save(f, value):
            h = original_save(f, value)
            if effect == 'inside' and f.name == 'state.pt' and f.parent.parent == root/'A'/orders[2]:
                require(not (f.parent / 'COMMIT').exists() and digest(f)==h, 'pause at wrong point')
                stop()
            return h
        def stamp(r, arm, tag, item):
            require(r == root and arm == 'A', 'wrong destination')
            if tag == orders[0] and effect == 'saving':
                stop()
            save(root / 'sync/A' / (tag + '.json'), item)
            if tag == orders[0] and effect == 'after':
                stop()
        if effect == 'before':
            stop()
        def forbidden(*args, **kwargs):
            raise ValueError('no evaluation')
        events = []
        result = 'done'
        try:
            guard.stop()
            with patch.object(engine112, 'save', interrupt_save), link.install(), restore.install(events), m.seed.loaders.install(), (
                    patch.object(cut.stream,'wait_peer',stamp)), patch.object(driver,'wait_peer',stamp), (
                    patch.object(driver,'block',guard.block)), patch.object(driver,'action_dev',forbidden), (
                    patch.object(m.seed.s.early,'action_dev',forbidden)):
                for k in program['order']:
                    driver.execute(root,'A',registered,program,maps,origins,None,k)
        except Paused:
            result = 'paused'
        receipt = guard.status(result)
        require(events == [v['key'] for v in guard.trace if v['reused']], 'detached restore')
        require(len(guard.expected) == {'before':0, 'lost':0, 'saving':1, 'after':1, 'between':2,
                                       'inside':3, 'none':4}[effect], 'pause position')
        require((result == 'done') == (effect == 'none'), 'stop result')
        summary = dict(receipt=receipt, restored=events, requests=passed)
        cases[label + '-' + effect] = save(point(root, attempt) / 'result.json', summary)
        return guard.expected
    rollout('prior', 'before')
    rollout('channel', 'lost')
    uninterrupted = rollout('reference', 'none')
    one = rollout('resumed', 'saving')
    three = rollout('resumed', 'inside', one)
    resumed = rollout('resumed', 'none', three)
    just_after = rollout('after', 'after')
    between = rollout('between', 'between')
    def semantic(rows):
        return [{k:v for k,v in r.items() if k not in ('file','receipt')} for r in rows]
    require(semantic(uninterrupted) == semantic(resumed)
            and semantic(one) == semantic(just_after) == semantic(resumed[:1])
            and semantic(between) == semantic(resumed[:2]) and semantic(three) == semantic(resumed[:3]),
            'continuation diverged')
    for item in resumed:
        require(set(item['parts']) == {'net','adam','counters','history','queue','rng'}, 'missing state')
    faults = {}
    for label, target in [('lost_stamp','sync'),('bad_commit','COMMIT'),('wrong_state','state.pt'),
                          ('wrong_tape','tape.bin'),('wrong_config','config'),('wrong_receipt','receipt.json')]:
        dst = home / label
        shutil.copytree(home / 'after', dst, ignore=shutil.ignore_patterns('control'))
        folder = dst / 'A' / orders[0]
        files = {'sync': dst/'sync/A'/(orders[0]+'.json'), 'config':folder/'contract.json'}
        path = files.get(target, next(folder.glob('gen-*')) / target)
        require(checked_path(path).is_relative_to(dst), 'fault scope')
        # Disposable copies only.
        with path.open('ab') as f:
            f.write(b'!')
        faults[label] = rejected(lambda: Guard(driver,dst,'0'*32,program,copy.deepcopy(one)))
    gap = home / 'gap'
    (gap/'A'/orders[-1]).mkdir(parents=True)
    faults['suffix'] = rejected(lambda: Guard(driver,gap,'0'*32,program,[]))
    # One active generation cannot be reissued. A request during an assessment
    # completes only that assessment before admitting another one.
    check = home / 'mock'
    check.mkdir()
    token = uuid.uuid4().hex
    issued = []
    for n in (1,2):
        if run.signal(check,token):
            break
        exclusive(check/f'{n}.intent',dict(n=n))
        exclusive(point(check,token)/'PAUSE.json',dict(attempt=token))
        issued.append(n)
        exclusive(check/f'{n}.result',dict(n=n))
    require(issued==[1] and rejected(lambda: exclusive(check/'1.intent',dict(n=1))), 'double issue')
    def pair():
        old = run.HISTORY
        with patch.object(run,'HISTORY',check/'attempts'), patch.object(run,'CUT',check/'cut'):
            p, req = run.live_plan('start',registered)
            faults['concurrent'] = rejected(lambda: run.live_plan('start',registered))
            identity = digest(p/'request.json')
            n = '96101'
            where = point(run.CUT / n,req['attempt'])
            ticket = dict(subject=n,request=identity)
            exclusive(p/(n+'-admit.json'),ticket)
            start = exclusive(where/'start.json',dict(**ticket,pid=1,at='mock'))
            done = exclusive(where/'result.json',dict(kind='done',attempt=req['attempt'],root=name(run.CUT/n)))
            exclusive(run.CUT / n / 'done.json',dict(complete=True))
            run.controller_pause('0001',req['attempt'])
            exclusive(p/'paused.json',dict(attempt=req['attempt'],request=identity,members={
                n:dict(attempt=req['attempt'],result=done,start=start), '96102':None}))
            require(not (run.CUT/'frozen.json').exists(), 'premature pair')
            _, next_req = run.live_plan('resume',registered)
            require(next_req['previous']['96102'] is None and next_req['previous_pause']==digest(p/'paused.json'),
                    'pair continuation')
        require(run.HISTORY==old, 'history mock escaped')
    pair()
    # Exact same protocol used by the parent for an acknowledgement and a refusal.
    series = home / 'mock-channel'
    series.mkdir()
    save(series/'registration.json',dict(spec=dict(program=program)))
    question = dict(subject='96101',request=registered,attempt=token,index=0,tag=orders[0],previous=None)
    def answer(pause, query):
        stream = SimpleNamespace(stdin=io.BytesIO(),stdout=io.BytesIO(run.PREFIX+pack(query)+b'\n'))
        with patch.object(run,'CUT',series):
            run.dialogue(stream,io.BytesIO(),'96101',registered,token,lambda:pause)
        return stream.stdin.getvalue().strip()
    require(answer(False,question)==sha(pack(question)).encode() and answer(True,question)==b'PAUSE','pipe')
    faults['wrong_request'] = rejected(lambda:answer(False,dict(question,index=1)))
    with patch.object(run.os,'read',return_value=b''):
        require(not run.handshake(question,timeout=1), 'lost parent')
    with patch.object(run.queue.Queue,'get',side_effect=run.queue.Empty), patch.object(run.os,'read',return_value=b''):
        require(not run.handshake(question,timeout=.01),'timeout')
    real_pipe = {}
    for label in ('ok', 'stop', 'eof', 'timeout'):
        args = [sys.executable, '-B', '-u', '-X', 'utf8', str(ENTRY), 'pipe', label]
        with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            line = proc.stdout.readline()
            require(line.startswith(run.PREFIX), 'channel startup')
            body = json.loads(line[len(run.PREFIX):])
            require(body == dict(case=label), 'channel request')
            if label == 'timeout':
                proc.wait(timeout=10)
                msg = proc.stdout.read()
            else:
                payload = {'ok':sha(pack(body)).encode()+b'\n','stop':b'PAUSE\n','eof':b''}[label]
                msg, _ = proc.communicate(input=payload,timeout=10)
            expected = b'ACK' if label=='ok' else b'DENY'
            require(proc.returncode == 0 and msg.strip()==expected, 'channel ' + label)
            real_pipe[label] = msg.decode().strip()
    return dict(scenarios=cases, controls=faults, pipe=real_pipe, snapshots=semantic(resumed), source=basis['B12'],
                train_commands=sum(x['end']['commands']for x in (resumed[1],resumed[3]))*2
                    +one[0]['end']['commands']+between[-1]['end']['commands'],
                train_updates=sum(x['end']['updates']for x in (resumed[1],resumed[3]))*2
                    +one[0]['end']['updates']+between[-1]['end']['updates'],
                real_measurements=0, assessment_pause='mock only', selection=False)


if __name__ == '__main__':
    mode,key = sys.argv[1:]
    if mode == 'pipe':
        print('ACK' if run.handshake(dict(case=key), timeout=.2 if key=='timeout' else 5) else 'DENY')
        sys.exit(0)
    config = settings()
    home = archive.BASE / 'tests' / sha(pack(config))[:14]
    if mode == 'register':
        require(key == SEAL and not os.path.lexists(home), 'registration')
        archive.confirm(SEAL, True)
        print(name(home), exclusive(home/'registration.json',config))
    elif mode == 'run':
        require(digest(home/'registration.json') == key == sha(pack(config)), 'settings')
        archive.confirm(SEAL, True)
        exclusive(home/'opening.json',dict(registration=key))
        result=tests(home,config)
        require(settings()==config,'code changed')
        print(name(home), exclusive(home/'verified.json',dict(registration=key,**result)))
    else:
        raise ValueError(mode)
