"""Synthetic M-68 regression tests. No trainer, weights, real dev or filesystem output."""
from contextlib import contextmanager
from types import SimpleNamespace as NS
import json
import unittest
from unittest.mock import patch

import cutmeasure112 as c
from scope112 import X, D, name, require, pack, sha


FIRST = 'grpo-g4-grpo-s95002-retry-16-groups'
SECOND = 'grpo-g4-grpo-s95002-family-fixed-r2'


class PairTest(unittest.TestCase):
    def setUp(self):
        self.home = X / 'fake-roots'
        self.out = X / 'fake-cut'
        self.files = {}
        self.states = {}
        self.subjects = {}
        self.calls = []
        self.evals = []
        self.obtained = []
        self.accepted = []
        self.change = None
        self.commands = []
        self.evidence_error = None
        self.request_error = None
        for key, value in [('read', self.read), ('digest', self.digest)]:
            guard = patch.object(c, key, value)
            guard.start()
            self.addCleanup(guard.stop)
        programs = {key: [dict(budget=n) for n in limits]
                    for key, limits in [(FIRST, c.D25), (SECOND, c.R2)]}
        self.spec = dict(seeds=list(c.SEEDS), master='roots', measure=list(c.D25),
                         program=dict(order=[FIRST, SECOND], programs=programs, dev=[]))
        driver = NS(configure=lambda *_: (None, ['task']), tag=lambda k, n: f'{k}-{n}',
                    obtain=self.obtain, initial_weights=lambda v: v,
                    receipt=lambda m: dict(key=m['semantic'], weights=m['weights']))
        self.cut = NS(OUT=self.out, ID_FILE=X / 'fake-ids.json', FIRST=FIRST, SECOND=SECOND,
                      config=lambda: (self.home, c.BOUNDARY, self.spec), driver=driver,
                      attach=lambda base, n, master: base / str(n), derived=self.derived,
                      stream=NS(stats_of=lambda rows: dict(groups=len(rows))),
                      coverage=NS(trace=lambda rows, native: dict(count=1, groups=len(rows))))
        self.files[self.cut.ID_FILE] = dict(native=['task'])
        self.files[self.out / 'registration.json'] = c.BOUNDARY
        for n in c.SEEDS:
            self.subject(n)
        self.freeze()
        self.m = self.runtime()

    def read(self, path):
        return json.loads(pack(self.files[path]))

    def digest(self, path):
        return sha(pack(self.files[path]))

    def checked(self, path, expected=None):
        value = self.digest(path)
        require(not expected or expected == value, 'changed signed file')
        return value

    def write(self, path, data):
        require(path not in self.files, 'repeat')
        self.files[path] = self.copy(data)
        return self.digest(path)

    @staticmethod
    def copy(data):
        return json.loads(pack(data))

    def derived(self, prior, seed, master):
        actor = f'net-{seed}'
        key = f'B12-{seed}'
        return {}, {'grpo': (key, actor)}, dict(seed=seed, subject=f'done-{seed}',
                                                B12=dict(key=key, weights=actor))

    def subject(self, seed):
        n = str(seed)
        root = self.out / n
        prior = self.home / n
        _, _, basis = self.derived(prior, seed, 'roots')
        b12 = basis['B12']
        self.subjects[n] = dict(done=basis['subject'], states=dict(B12=dict(receipt=b12)))
        self.files[prior / 'observed.json'] = dict(master='roots',
            scores={f'B{i:02}': dict(weights=b12['weights']) for i in range(1, 13)},
            record=dict(frozen=basis['subject'], pilot=dict(gate=dict(gate=False))))
        reg = self.write(root / 'registration.json',
                         dict(master=c.BOUNDARY, basis=basis, program=self.spec['program']))
        reads = self.write(root / 'reads.json', [])
        outputs = {}
        for branch, rules in self.spec['program']['programs'].items():
            before, tape, group = b12['key'], b'', 0
            report = outputs[branch] = []
            for cfg in rules:
                budget = cfg['budget']
                tag = self.cut.driver.tag(branch, budget)
                loc = root / 'A' / tag
                contract = dict(registration=reg, parent=before, branch=tag, seed=95002,
                    width=4, budget=budget, unit='groups', codec='zlib', prefix=sha(tape),
                    tasks=sha(pack(['task'])), config=cfg, options=dict(initial=b12['weights'],
                    origin='grpo', selection=sha(pack(None))))
                self.write(loc / 'contract.json', contract)
                for commands in [budget - 1, budget + 1]:
                    group += 1
                    tape += pack(dict(group=group, commands=commands, updates=group)) + b'\n'
                end = dict(groups=group, commands=budget + 1, updates=group)
                before = tag + '-' + n
                meta = dict(identity=contract, semantic=before, weights='net-' + before,
                            state='state-' + before, end=end)
                self.states[loc] = (meta, dict(counters=end, queue=dict(i=group)), tape,
                                    dict(stats=dict(groups=2)))
                report.append(dict(stage=tag, key=before, **end))
                self.write(root / 'sync/A' / (tag + '.json'), self.cut.driver.receipt(meta))
            self.write(root / 'A/reports' / (branch + '.json'), report)
        self.write(root / 'done.json', dict(registration=reg, outputs=outputs, reads=reads))

    def freeze(self):
        self.frozen = self.out / 'frozen.json'
        self.files[self.frozen] = dict(master=c.BOUNDARY,
            outputs={str(n): self.digest(self.out / str(n) / 'done.json') for n in c.SEEDS})

    def obtain(self, loc, contract):
        self.obtained.append(loc)
        return self.states[loc]

    def tree(self, base):
        return {name(p): self.digest(p) for p in self.files if p.is_relative_to(base)}

    def runtime(self):
        root_tool = X / 'fake-root-tool.py'
        roots = self.home / 'verified.json'
        self.write(roots, dict(address='roots-proof'))
        self.write(root_tool, 'roots')
        self.write(c.ENTRY, 'cut')
        p = patch.object(c, 'ROOT_TOOL', self.digest(root_tool))
        p.start()
        self.addCleanup(p.stop)
        trained = self.home / 'training.json'
        self.write(trained, dict(subjects=self.subjects, command={}))
        owner = dict(cohort=c.COHORT, protocol='cut', registration=c.BOUNDARY)
        self.write(X / 'fake-ct.py', 'claims')
        def publish(p, req, ctx):
            self.calls.append(name(p))
            self.write(p, req)
            self.write(p.parent / 'score.json', dict(weights=req[2]))
        def publication(token, h):
            return dict(marker=h, release='published', actor=self.files[D / token][2])
        def validate(key):
            summary = self.write(self.out / 'verified.json', key)
            index = {name((D / f).parent): dict(marker='published',
                     score=self.files[(D / f).parent / 'score.json']) for f in self.calls}
            self.write(X / 'fake-accept/cut.json',
                       dict(master=owner, measurements=index, teachers={}, summary=summary))
        def confirm(key, groups):
            self.accepted.append(key)
            ctx, entries, ready, _ = groups[0]
            sources = {name(p): self.digest(p) for p, _ in entries}
            decl = self.write(X / 'fake-claims/cut.json',
                dict(name=key, sources=sources, registration=ctx['authority'],
                     script=self.digest(X / 'fake-ct.py'), count=len(ready),
                     claims={k: publication(k, h) for k, h in ready.items()}))
            signed = dict(commands=sources, guard=ctx['guard'], claims=ready,
                          reported=ready, restored={})
            self.write(X / 'fake-confirm/cut.json',
                dict(count=len(ready), supplemental=self.evidence_error == 'recovery',
                     declaration=decl, location=name(X / 'fake-claims'), groups={ctx['key']: signed}))
            if self.evidence_error == 'replacement':
                self.commands[0][1]['completed'] = 'later'
                self.files[self.commands[0][0]] = self.commands[0][1]
        def missing(*paths):
            require(all(p not in self.files for p in paths), 'prior evidence')
        def prepare(mod, ctx, hints):
            return {k: self.digest(D / k) for k in self.calls}
        return NS(ROOT=self.home, FINISH=roots, ENTRY=root_tool, TRAINED=self.digest(trained),
            training=NS(FINISH=trained, frozen_tree=self.tree, no_command=lambda k: None,
                        once_only=self.write), training_receipt=lambda h: self.read(trained),
            s=NS(early=NS(setup=lambda: None)), checked=self.checked, missing=missing,
            result=lambda k: dict(address=k), branch_source=lambda *_: None,
            runner=NS(BASE=X / 'fake-runner', validate=lambda: 'authority', invoke=self.invoke),
            seed=NS(cut=self.cut, BASE=X / 'fake-accept', label=lambda k: (self.out, owner),
                    panel=lambda: ['toy'], validate=validate),
            once=NS(key=lambda folder, who, w, panel: [name(folder), who, w, panel]),
            ct=NS(BASE=X / 'fake-claims', publication=publication, ENTRY=X / 'fake-ct.py'), worker=NS(ic=NS(BASE=X / 'fake-confirm', confirm=confirm)),
            g=NS(prepare=prepare, install=self.install, archived=lambda _: self.commands,
                 booking=lambda p: p, publish=publish))

    @contextmanager
    def install(self, mod, ctx, existing, emit):
        self.emit, self.ctx = emit, ctx
        yield

    def invoke(self, driver, args):
        self.assertEqual((driver, args), ('seedguard112', ['measure', 'cut']))
        self.assertEqual(len(self.obtained), 26)
        for n in c.SEEDS:
            root = self.out / str(n)
            for budget in c.D25:
                dest = root / f'D25-{budget}'
                actor = self.states[root / 'A' / f'{FIRST}-{budget}'][0]['weights']
                req = self.m.once.key(dest, self.m.seed.label('cut')[1], actor, ['toy'])
                if self.request_error:
                    req[self.request_error] = 'foreign'
                if self.change:
                    self.change(len(self.calls))
                self.emit(dest / 'dev-start.json', req, self.ctx)
                self.evals.append(dest)
            for j, budget in enumerate(c.R2, 1):
                self.write(root / f'coverage/{budget}.json', dict(count=1, groups=2*j))

        claims = {k: self.digest(D / k) for k in self.calls}
        if self.evidence_error == 'missing':
            return
        if self.evidence_error == 'partial':
            claims.pop(self.calls[-1])
        if self.evidence_error == 'empty':
            claims.clear()
        cmd = dict(started='a', completed='b', authority=self.ctx['authority'],
                   key=self.ctx['key'], claims=claims)
        path = self.m.runner.BASE / 'attempts' / (cmd['key'] + '-' + sha(b'a')[:14] + '.json')
        self.write(path, cmd)
        self.commands.append((path, cmd))
        if self.evidence_error == 'duplicate':
            self.commands.append((path, cmd))

    def assess(self):
        return c.run(self.m, self.digest(self.m.FINISH), self.digest(self.frozen))

    def blocked(self, count=0):
        with self.assertRaises((ValueError, KeyError)):
            self.assess()
        self.assertEqual((len(self.calls), len(self.evals), self.accepted), (count, count, []))

    def test_complete_even_with_failed_gate_and_low_coverage(self):
        self.assertEqual(self.assess(), self.digest(c.FINISH))
        self.assertEqual(self.calls, [name(self.out / str(n) / f'D25-{b}/dev-start.json')
                                     for n in c.SEEDS for b in c.D25])
        self.assertEqual(self.accepted, ['cut'])
        self.assertEqual(len(self.evals), 4)

    def test_last_r2_missing(self):
        del self.states[self.out / f'96102/A/{SECOND}-720896']
        self.blocked()
        self.assertEqual(len(self.obtained), 26)
        self.assertNotIn(c.GUARD, self.files)

    def test_last_r2_queue(self):
        self.states[self.out / f'96102/A/{SECOND}-720896'][1]['queue']['i'] -= 1
        self.blocked()

    def test_second_b12_changed(self):
        self.files[self.m.training.FINISH]['subjects']['96102']['states']['B12']['receipt']['key'] = 'other'
        self.blocked()

    def test_no_inheritance_from_d25(self):
        self.files[self.out / f'96102/A/{SECOND}-65536/contract.json']['parent'] = f'{FIRST}-131072-96102'
        self.blocked()

    def test_wrong_tape_prefix(self):
        self.files[self.out / f'96102/A/{SECOND}-720896/contract.json']['prefix'] = 'wrong'
        self.blocked()

    def test_wrong_delta_stats(self):
        self.states[self.out / f'96102/A/{SECOND}-720896'][3]['stats']['groups'] = 22
        self.blocked()

    def test_wrong_actor_or_owner(self):
        for index in (1, 2, 3):
            with self.subTest(field=index):
                self.request_error = index
                self.blocked()
                del self.files[c.GUARD]
                self.obtained.clear()

    def test_weights_changed_after_precheck(self):
        def replace(i):
            self.files[self.out / f'96102/sync/A/{FIRST}-131072.json']['weights'] = 'changed'
        self.change = replace
        self.blocked()

    def test_change_between_requests(self):
        def replace(i):
            if i == 1:
                self.files[self.out / f'96102/sync/A/{SECOND}-720896.json']['weights'] = 'changed'
        self.change = replace
        self.blocked(1)

    def test_missing_b12(self):
        del self.files[self.m.training.FINISH]['subjects']['96102']['states']['B12']
        self.blocked()

    def test_missing_pilot(self):
        del self.files[self.home / '96102/observed.json']['record']['pilot']
        self.blocked()

    def test_changed_freeze(self):
        with self.assertRaisesRegex(ValueError, 'changed signed file'):
            c.run(self.m, self.digest(self.m.FINISH), '0' * 64)
        self.assertEqual(self.obtained, [])
        self.assertEqual(self.calls, [])

    def check_rejected_report(self, error, reached_confirm=False):
        self.evidence_error = error
        with self.assertRaises(ValueError):
            self.assess()
        self.assertEqual(self.accepted, ['cut'] if reached_confirm else [])
        self.assertEqual(len(self.calls), 4)
        self.assertNotIn(c.FINISH, self.files)

    def test_missing_report(self):
        self.check_rejected_report('missing')

    def test_empty_report(self):
        self.check_rejected_report('empty')

    def test_incomplete_report(self):
        self.check_rejected_report('partial')

    def test_duplicate_report(self):
        self.check_rejected_report('duplicate')

    def test_replaced_after_confirmation(self):
        self.check_rejected_report('replacement', True)

    def test_no_recovery_of_new_claims(self):
        self.check_rejected_report('recovery', True)

    def test_missing_roots_assessment(self):
        del self.files[self.m.FINISH]
        with self.assertRaises(KeyError):
            c.run(self.m, '0' * 64, self.digest(self.frozen))
        self.assertEqual(self.obtained, [])
        self.assertEqual(self.evals, [])


if __name__ == '__main__':
    unittest.main()
