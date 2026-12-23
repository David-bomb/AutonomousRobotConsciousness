"""Synthetic checks of the assembled functions. Run via test_revision.py only."""
import ast
import copy
import gzip
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

if __name__ != "__main__":
    raise unittest.SkipTest("Use the isolated test_revision.py entry point")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = Path(sys.argv[1])
SRC, SCRATCH = WORK / "src", WORK / "scratch"
if (not __debug__ or not sys.flags.isolated or not sys.dont_write_bytecode
        or os.environ.get("CUDA_VISIBLE_DEVICES") != "-1" or WORK.parent != ROOT / "tmp"
        or not WORK.name.startswith("revision-qa-") or any(p.resolve() != p for p in (SRC, SCRATCH))):
    raise SystemExit("Use the isolated test_revision.py entry point")


def guard(event, args):
    if event in ("socket.connect", "subprocess.Popen", "os.system"):
        raise PermissionError(event)
    if event not in {"open", "os.listdir", "os.scandir", "os.mkdir", "os.rename", "os.remove",
                     "os.rmdir", "os.truncate", "os.link", "os.symlink", "os.chdir"}:
        return
    write = (event not in ("open", "os.listdir", "os.scandir") or
             event == "open" and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
    for arg in args[:2] if event in ("os.rename", "os.link", "os.symlink") else args[:1]:
        if not isinstance(arg, (str, bytes)):
            continue
        p = Path(os.path.abspath(os.fsdecode(arg)))
        if p.is_relative_to(SCRATCH):
            continue
        if write and p.is_relative_to(ROOT):
            raise PermissionError((event, p))
        if p.is_relative_to(SRC):
            if event == "open" and p.suffix != ".py":
                raise PermissionError(("non-source input", p))
            continue
        if p.is_relative_to(ROOT) and not (p.is_relative_to(ROOT / "venv") or p.is_relative_to(HERE)):
            raise PermissionError(("working project", p))


sys.addaudithook(guard)
tempfile.tempdir = str(SCRATCH)


def folder(n):
    return SRC / "results" / f"E-{n:04d}"


def module(n, name):
    sys.path.insert(0, str(folder(n)))
    value = importlib.import_module(name)
    assert Path(value.__file__) == folder(n) / (name + ".py")
    return value


import numpy as np
import torch

torch.set_num_threads(1)
torch.cuda._lazy_init = Mock(side_effect=AssertionError("GPU access"))
def check_cases(*modules):
    suite = unittest.TestSuite()
    for mod in modules:
        suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(mod))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    torch.cuda._lazy_init.assert_not_called()
    if not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)


# E-0104 installs a process-wide guard against every path containing "official".
# The historical E-0095 tests generate a toy directory of that name. Keep the
# suites in different processes and retain all access controls in both.
if sys.argv[2:] == ["legacy"]:
    check_cases(module(95, "test_jsonl_resume"), module(95, "test_report_review"))
    raise SystemExit(0)
if sys.argv[2:] != ["current"]:
    raise SystemExit("Unknown suite")
paired = module(104, "paired")
series = module(95, "series")
common = module(95, "common")
blocks = module(95, "block_restore")
report = module(95, "close_report")
gen = module(106, "generations")
engine = module(112, "engine112")
ppo = module(66, "ppo66")
assert paired.trainer.snapshot is series.snapshot and paired.TrainingTape is series.TrainingTape


def functions(path, names, **context):
    """Use exact definitions when importing the driver would require a registered archive."""
    tree = ast.parse(path.read_bytes(), str(path))
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(keep) == len(names) and {n.name for n in keep} == set(names)
    exec(compile(ast.Module(keep, []), str(path), "exec"), context)
    return NS(**{n.name: context[n.name] for n in keep})


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)


class Likelihoods(Fixture):
    def update(self, n, error):
        class Constant(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.route = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
                self.turn = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))

            def forward(self, x):
                self.calls.append((len(x), torch.is_grad_enabled()))
                return torch.cat((self.route, self.turn)).expand(len(x), 2)

        net = Constant()
        net.calls = []
        self.net = net
        self.step = Mock()  # No optimizer, no change of weights.
        opt = NS(zero_grad=net.zero_grad, step=self.step)
        prev = np.full(n, -math.log(2.))
        prev[-1] += error
        rec = dict(reward=1., success=1, steps=n, moves="0" * n)
        convert = ppo.tensors
        with (patch.object(ppo, "tensors", lambda fields, _: convert(fields, "cpu")),
              patch.multiple(torch.cuda, max_memory_allocated=lambda: 0, max_memory_reserved=lambda: 0)):
            return ppo.update(net, opt, [(rec, (np.arange(n),), prev)], NS(permutation=np.arange), None)

    def test_tail_and_nonfinite_fail_before_first_step(self):
        for error in (0.01, np.inf, np.nan, -1000.):
            with self.subTest(error=error), self.assertRaises(ValueError):
                self.update(129, error)
            self.step.assert_not_called()
            self.assertEqual(self.net.calls, [(64, False), (64, False), (1, False)])

    def test_full_maximum_includes_last_step(self):
        result = self.update(1173, 5e-5)
        self.assertEqual(result["initial_ratio_steps"], 1173)
        self.assertAlmostEqual(result["max_initial_ratio_error"], 1 - math.exp(-5e-5))
        self.assertEqual(self.net.calls[:19], [(64, False)] * 18 + [(21, False)])
        self.assertEqual(self.step.call_count, 38)
        self.assertFalse(any(p.count_nonzero() for p in self.net.parameters()))


def sample(i):
    return dict(net={"a": torch.tensor([float(i)])}, adam={"average": torch.tensor([i])},
                rng={"cpu": (42, i)}, queue={"i": i}, history={"g": i},
                counters=dict(groups=i, commands=4*i, updates=i))


def group(i):
    rides = [dict(name="example", commands="2", steps=1, status="SUCCESS", success=1)] * 4
    return dict(group=i, wins=4, commands=i*4, updates=i, rides=rides)


def segment(i):
    return gen.pack(group(i)) + b"\n"


def file_lock():
    if os.name == "nt":
        import msvcrt
        return msvcrt
    return NS(locking=lambda *args: None, LK_NBLCK=0)


class Restarts(Fixture):
    def scenario(self, file, stop, corrupt=False):
        root = self.root / str(len(list(self.root.iterdir())))
        label = "demo"
        home = root / label
        plan = dict(label=label)
        key = gen.bind(home / "registration.json", plan)
        store = gen.Store(home / "generations", label, key, [8, 16])
        store.commit(sample(0), b"", 8)
        store.commit(sample(1), segment(1), 8)
        if stop:
            with self.assertRaises(InterruptedError):
                store.commit(sample(2), segment(2), 8, stop)
        if corrupt:
            bad = store.commit(sample(2), segment(2), 8)
            (bad.folder / "COMMIT").write_bytes(b"wrong")

        def load(e, learner, c, state):
            learner.commands = state["counters"]["commands"]
            return {}

        def step(e, learner, c, history, budget):
            learner.commands += 4
            return segment(learner.commands // 4)

        fake_dev = Mock(return_value={"dev": 0})
        start = lambda *a: NS(net=Mock(), optim=NS(state={}))
        driver = functions(file, ["execute"], Store=gen.Store, bind=gen.bind, read=gen.read, check=gen.require,
                           decode=gen.decode, msvcrt=file_lock(), init=start, plan=lambda *a: plan, BR=root,
                           snapshot=lambda e, l, c, h: sample(l.commands // 4), block=step, install=load,
                           time=time, print=Mock(), require_strict=Mock(), dev=fake_dev, validate_adam=Mock(),
                           digest=common.digest, Z=file.parent)
        args = (NS(torch=None, course=None), NS(steps=[8, 16], width=4))
        if corrupt:
            with self.assertRaisesRegex(ValueError, "Truncated"):
                driver.execute(*args)
            self.assertFalse((home / "closed.json").exists())
            fake_dev.assert_not_called()
            return
        driver.execute(*args)
        final = store.recover()
        self.assertFalse(store.rejected)
        self.assertEqual(len(store.unfinished), int(stop not in (None, "COMMIT")))
        # At 16 commands two new groups share a single checkpoint.
        self.assertEqual([frame.end["commands"] for frame in store.frames], [0, 4, 8, 16])
        self.assertEqual([frame.receipt["budget"] for frame in store.frames], [8, 8, 8, 16])
        self.assertEqual(final.end, sample(4)["counters"])
        self.assertEqual(final.tape.hexdigest(), gen.sha(b"".join(map(segment, range(1, 5)))))
        self.assertEqual(gen.read(home / "closed.json")["key"], final.key)
        driver.execute(*args)
        self.assertEqual(fake_dev.call_count, 2)

    def test_interruption_and_confirmed_corruption(self):
        for n, file in [(109, "online109"), (110, "online110"), (110, "restricted110"), (111, "online110")]:
            for stop in (None, "groups.jsonl", "state.pt", "receipt.json", "COMMIT", "corrupt"):
                with self.subTest(n=n, file=file, stop=stop):
                    self.scenario(folder(n) / (file + ".py"), None if stop == "corrupt" else stop, stop == "corrupt")

    def test_two_restarts_preserve_identity_and_attempts(self):
        home = self.root / "B"
        reg = self.root / "train.json"
        key = gen.bind(reg, {"seed": 42})
        gen.bind(home / "run.json", dict(branch="B", registration=key, experiment="E-0106"))
        store = gen.Store(home / "generations", "B", key, [8])
        store.commit(sample(0), b"", 8)
        good = store.commit(sample(1), segment(1), 8)
        install = Mock(return_value=(None, None, None))
        entry = functions(folder(106) / "train106.py", ["train"], ROOT=self.root, TRAIN=reg,
                          strict=Mock(), registration=lambda _: {"seed": 42}, bind=gen.bind, read=gen.read,
                          put=gen.put, pack=gen.pack, require=gen.require, Store=gen.Store, BUDGETS=[8],
                          record_restart=gen.record_restart, load_original=Mock(), install=install,
                          finished=lambda _: True, progress=Mock(), msvcrt=file_lock())
        restarts = home / "restarts"
        receipt = restarts / (good.key + ".json")
        for stage in ("groups.jsonl", "receipt.json"):
            with self.assertRaises(InterruptedError):
                store.commit(sample(2), segment(2), 8, stage)
            entry.train("B", True, False)
            if stage == "groups.jsonl":
                first = receipt.read_bytes()
            else:
                self.assertEqual(first, receipt.read_bytes())
        self.assertNotIn("rejected", gen.read(receipt))
        attempts = [gen.read(p) for p in (restarts / "attempts" / good.key).glob("*.json")]
        self.assertEqual(sorted(len(a["unfinished"]) for a in attempts), [1, 2])
        self.assertEqual(len({a["attempt"] for a in attempts}), 2)
        legacy = dict(gen.read(receipt), rejected=[["old"]])
        receipt.write_bytes(gen.pack(legacy))
        entry.train("B", True, False)
        self.assertEqual(gen.read(receipt), legacy)
        self.assertEqual(install.call_count, 3)
        receipt.write_bytes(gen.pack(dict(legacy, groups=2)))
        with self.assertRaisesRegex(ValueError, "Restart state changed"):
            entry.train("B", True, False)
        self.assertEqual(install.call_count, 3)

    def test_redirected_restart_refused_before_install(self):
        store = gen.Store(self.root / "st", "demo", "key", [4])
        store.commit(sample(0), b"", 4)
        head = store.recover()
        out = self.root / "rest"
        for redirect in (out, out / "attempts", out / "attempts" / head.key, out / (head.key + ".json")):
            with (patch.object(Path, "is_symlink", lambda p: p == redirect),
                  self.assertRaisesRegex(ValueError, "Redirected")):
                gen.record_restart(out, head, [], [], gen.bind, gen.put, gen.pack, self.fail)
        self.assertFalse(out.exists())

    def test_gap_fork_missing_base_and_component_corruption(self):
        store = gen.Store(self.root / "st", "demo", "key", [8, 16])
        with self.assertRaises(InterruptedError):
            store.commit(sample(0), b"", 8, "receipt.json")
        with self.assertRaisesRegex(ValueError, "initial generation"):
            store.restore(self.fail)
        store.commit(sample(0), b"", 8)
        store.commit(sample(1), segment(1), 8)
        a = store.commit(sample(2), segment(2), 8)
        store.commit(sample(3), segment(3), 16)
        for n in ("state.pt", "receipt.json", "groups.jsonl", "COMMIT"):
            p = a.folder / n
            raw = p.read_bytes()
            p.write_bytes(b"corrupted")
            self.assertEqual(store.recover().end, sample(1)["counters"])
            self.assertTrue(store.rejected)
            p.write_bytes(raw)
            self.assertEqual(store.recover().end, sample(3)["counters"])
        marker = a.folder / "COMMIT"
        marker.rename(a.folder / "interrupted")
        self.assertEqual(store.recover().end, sample(1)["counters"])
        self.assertTrue(store.rejected)
        marker.with_name("interrupted").rename(marker)
        store.commit(sample(2), segment(2), 8)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            store.recover()


class Journal(Fixture):
    def setUp(self):
        super().setUp()
        self.md = self.root / "journal.md"
        self.log = self.root / "events.jsonl"
        self.out = self.root / "result.md"
        self.out.write_bytes(b"report")
        self.records = [dict(time=f"2026-12-01T10:0{i}", action="record", summary="готово",
                             run=f"C95-{i:03d}", artifact=self.out.name) for i in range(5)]
        self.rows = list(map(common.journal_row, self.records))
        self.log.write_bytes(b"".join(gen.pack(r) + b"\n" for r in self.records))
        self.completion = {"report": common.digest(self.out), "best": {"score": 0}, "configs": []}
        for mod in (common, report):
            self.enterContext(patch.multiple(mod, HERE=self.root, JOURNAL=self.md))

    def markdown(self, rows):
        return "\r\n".join(["intro", "## Поэтапное обучение RL", "| C95-BANK · 09.12 | manual |",
                            "<details>", "| id | data |", "|---|---|", *rows, "</details>", "",
                            "## Запуски новой серии", "end"]).encode()

    def test_insert_only_missing_preserve_markdown_and_order(self):
        for omitted in ({0}, {2}, {4}, {1, 2, 4}):
            self.md.write_bytes(self.markdown([r for i, r in enumerate(self.rows) if i not in omitted]))
            with self.assertRaises(ValueError):
                report.verify_journal()
            self.assertEqual(report.verify_journal(repair_close=True), 5)
            self.assertEqual(self.md.read_bytes(), self.markdown(self.rows))
            self.assertEqual(report.verify_journal(), 5)

    def test_existing_or_new_close_and_no_new_event_on_repeat(self):
        self.md.write_bytes(self.markdown(self.rows[1:]))
        self.assertEqual(report.ensure_closure(self.completion), 6)
        new_close = common.journal_row(common.lines(self.log)[-1])
        self.assertEqual(self.md.read_bytes(), self.markdown([*self.rows, new_close]))
        saved = self.log.read_bytes()
        self.md.write_bytes(self.markdown(self.rows[:2] + self.rows[3:]))
        for _ in range(2):
            self.assertEqual(report.ensure_closure(self.completion), 6)
        self.assertEqual(self.log.read_bytes(), saved)
        self.assertEqual(self.md.read_bytes().count(b"C95-CLOSE"), 1)
        self.assertIn(self.rows[2].encode(), self.md.read_bytes())

    def test_first_event_inside_empty_table_and_unterminated_tail(self):
        self.log.rename(self.root / "previous")
        self.md.write_bytes(self.markdown([]))
        common.event("C95-001", "registration", "new", self.out)
        row, = common.lines(self.log)
        self.assertEqual(self.md.read_bytes(), self.markdown([common.journal_row(row)]))
        self.log.write_bytes(self.log.read_bytes().rstrip(b"\r\n"))
        common.event("C95-002", "registration", "second", self.out)
        records = common.lines(self.log)
        self.assertEqual(records[0], row)
        self.assertEqual(self.md.read_bytes(), self.markdown(list(map(common.journal_row, records))))

    def test_ambiguous_layout_rejected_before_tail_or_close_is_written(self):
        bad = self.markdown(self.rows).replace(b"</details>", b"</details>\r\n<details>\r\n</details>")
        self.md.write_bytes(bad)
        raw = self.log.read_bytes()
        for data in (raw, raw.rstrip(b"\n"), raw + b'{"run":"incomplete'):
            self.log.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "layout"):
                report.ensure_closure(self.completion)
            self.assertEqual(self.log.read_bytes(), data)
            self.assertEqual(self.md.read_bytes(), bad)
            self.assertFalse(list(self.root.glob("*.partial-*")))

    def test_conflicts_duplicates_reordering_missing_evidence(self):
        rows = self.rows
        for bad in (rows + [rows[0]], rows[::-1], [rows[1].replace("record", "other")],
                    [rows[0].replace("E-0095", "other")]):
            original = self.markdown(bad)
            self.md.write_bytes(original)
            with self.assertRaises(ValueError):
                report.verify_journal(repair_close=True)
            self.assertEqual(self.md.read_bytes(), original)
        original = self.markdown(rows[:-1])
        self.md.write_bytes(original)
        prefix = self.log.read_bytes()
        for bad in (self.records[2], dict(self.records[2], artifact="absent"), {"broken": True}):
            self.log.write_bytes(prefix + gen.pack(bad) + b"\n")
            with self.assertRaises((ValueError, KeyError)):
                report.verify_journal(repair_close=True)
            self.assertEqual(self.md.read_bytes(), original)

    def test_repair_interrupted_or_concurrent_edit(self):
        before = self.markdown(self.rows[1:])
        self.md.write_bytes(before)
        with patch.object(Path, "replace", side_effect=OSError("interrupted")), self.assertRaises(OSError):
            report.verify_journal(repair_close=True)
        self.assertEqual(self.md.read_bytes(), before)
        self.assertFalse(list(self.root.glob(".c95-*.tmp")))

        def changed(record):
            self.md.write_bytes(before + b" edit")
            return common.journal_row(record)

        with patch.object(report, "journal_row", changed), self.assertRaisesRegex(ValueError, "changed"):
            report.verify_journal(repair_close=True)
        self.assertEqual(self.md.read_bytes(), before + b" edit")


def commands():
    # Interleaved arrival order, non-consecutive command counters as group IDs.
    return [dict(name=name, grpo_group=k, grpo_member=m, commands="0", steps=1,
                 success=1, status="SUCCESS", actual_return=1.)
            for m in (3, 0, 2, 1) for k, name in [(12, "one"), (73, "two")]]


def tape(rows):
    return b"".join(gen.pack(r) + b"\n" for r in rows)


class Groups(Fixture):
    def setUp(self):
        super().setUp()
        self.state = sample(2)
        self.ident = dict(unit="commands", start=dict(commands=0, updates=0),
                          current=["one", "two"], width=4, budget=8)
        self.rows = commands()

    def test_mixed_map_at_save_and_even_after_resealing_at_load(self):
        src = self.root / "good"
        engine.publish(src, self.ident, self.state, tape(self.rows))
        self.assertEqual(engine.load(src, self.ident)[2], tape(self.rows))
        self.rows[0]["name"], self.rows[1]["name"] = "two", "one"
        bad = tape(self.rows)
        with self.assertRaisesRegex(ValueError, "different maps"):
            engine.publish(self.root / "bad", self.ident, self.state, bad)
        self.assertFalse(list((self.root / "bad").glob("gen-*")))
        directory, = src.glob("gen-*")
        (directory / "tape.bin").write_bytes(bad)
        meta = gen.read(directory / "receipt.json")
        meta["tape"] = gen.sha(bad)
        meta["semantic"] = gen.sha(gen.pack({k: v for k, v in meta.items() if k not in ("state", "semantic")}))
        raw = gen.pack(meta)
        (directory / "receipt.json").write_bytes(raw)
        (directory / "COMMIT").write_bytes(gen.sha(raw).encode())
        with self.assertRaisesRegex(ValueError, "different maps"):
            engine.load_one(directory, self.ident)
        with self.assertRaisesRegex(ValueError, "no confirmed state"):
            engine.load(src, self.ident)

    def test_identifiers_width_and_membership(self):
        meta = dict(self.ident, end=self.state["counters"])
        engine.check_tape(tape(self.rows[::-1]), meta, self.state)
        for key, value in (("name", ""), ("name", None), ("grpo_member", 0), ("grpo_member", -1),
                           ("grpo_member", 3.), ("grpo_group", True), ("grpo_group", 12.), ("grpo_group", -1)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                engine.check_tape(tape([dict(self.rows[0], **{key: value}), *self.rows[1:]]), meta, self.state)
        for width in (0, True, 4.):
            with self.assertRaises(ValueError):
                engine.check_tape(tape(self.rows), dict(meta, width=width), self.state)
        single = copy.deepcopy(self.state)
        single["queue"]["i"] = 8
        ungrouped = [{k: v for k, v in r.items() if not k.startswith("grpo_")} for r in self.rows]
        engine.check_tape(tape(ungrouped), dict(meta, width=1), single)

    def test_nested_group_tape(self):
        meta = dict(self.ident, unit="groups", end=self.state["counters"])
        engine.check_tape(tape([group(1), group(2)]), meta, self.state)
        for value in (True, 1.):
            with self.assertRaisesRegex(ValueError, "group index"):
                engine.check_tape(tape([dict(group(1), group=value), group(2)]), meta, self.state)
        row = group(1)
        row["rides"][0] = dict(row["rides"][0], name="wrong")
        with self.assertRaisesRegex(ValueError, "different maps"):
            engine.check_tape(tape([row, group(2)]), meta, self.state)


def dummy_learner():
    result = NS(target=None, replay=[], cursor=0, credit=0, commands=0, updates=0, last_loss=0.,
                baseline=0., rng=random.Random(3), method="fake", cfg={}, optim=NS(state={}, state_dict=dict))
    result.net = NS(state_dict=lambda: {"counter": torch.tensor([result.commands])}, train=Mock())
    return result


class Tape(Fixture):
    def test_exact_legacy_serialization_and_constant_snapshot_io(self):
        for ascii_mode in (True, False):
            folder = self.root / str(ascii_mode)
            folder.mkdir()
            (folder / "plan.json").write_bytes(b"{}")
            track, checkpoint = folder / "train.jsonl", folder / "state.pt.gz"
            writer = series.TrainingTape(track, 0, None, ensure_ascii=ascii_mode)
            learner = dummy_learner()
            opens = []
            original = Path.open

            def observe(p, mode="r", *args, **kw):
                if p == track and "r" in mode:
                    opens.append(p.stat().st_size)
                return original(p, mode, *args, **kw)

            expected = b""
            for i in range(4):
                row = {"name": "ёж", "i": i}
                expected += (json.dumps(row, ensure_ascii=ascii_mode, separators=(",", ":")) + os.linesep).encode()
                with patch.object(Path, "open", observe), patch.object(torch.cuda, "get_rng_state", return_value=None):
                    writer.append([row])
                    series.snapshot(checkpoint, learner, None, set(), i, writer.size, initial="now", writer=writer)
                with gzip.open(checkpoint, "rb") as stream:
                    saved = torch.load(stream, weights_only=True, map_location="cpu")
                self.assertEqual(saved["binding"]["tape"], gen.sha(expected))
                self.assertEqual(saved["records_size"], len(expected))
            self.assertEqual(opens, [])
            with patch.object(Path, "open", observe):
                self.assertEqual(writer.verify(common.digest), gen.sha(expected))
            self.assertEqual(opens, [len(expected)])
            self.assertEqual(track.read_bytes(), expected)

    def test_resume_truncate_and_reject_wrong_checksum(self):
        track = self.root / "train.jsonl"
        track.write_bytes(b'{"i":1}\n')
        size, digest = track.stat().st_size, common.digest(track)
        track.write_bytes(track.read_bytes() + b"uncommitted")
        with self.assertRaises(ValueError):
            series.TrainingTape(track, size, digest)
        blocks.restore_tape(track, size)
        backup, = self.root.glob("uncredited-*.jsonl")
        self.assertEqual(backup.read_bytes(), b"uncommitted")
        with self.assertRaises(ValueError):
            series.TrainingTape(track, size, "wrong")
        writer = series.TrainingTape(track, size, digest)
        writer.append([{"i": 2}])
        self.assertEqual(writer.verify(common.digest), common.digest(track))
        with self.assertRaises(ValueError):
            writer.binding(track, size)
        with self.assertRaises(ValueError):
            writer.binding(self.root / "other", writer.size)
        track.write_bytes(track.read_bytes().replace(b"1", b"3"))
        # Even if the file metadata check cannot see the edit, final SHA must fail.
        writer.stamp = writer._stat()
        with self.assertRaisesRegex(ValueError, "Final tape"):
            writer.verify(common.digest)
        track.write_bytes(b"")
        with self.assertRaises(ValueError):
            writer.append([{}])

    def test_legacy_requires_trusted_tuple_and_binding_never_falls_back(self):
        track = self.root / "train.jsonl"
        track.write_bytes(b"expected")
        legacy = {"records_size": 8}
        check = series.TrainingTape.resume_prefix
        with patch.object(blocks, "check_binding") as trusted:
            self.assertEqual(check(track, legacy, common.digest), common.digest(track))
            trusted.assert_called_once_with(track.parent, legacy, None, common.digest(track))
            trusted.side_effect = ValueError("foreign legacy")
            with self.assertRaisesRegex(ValueError, "foreign legacy"):
                check(track, legacy, common.digest)
            for value in (None, {}, {"tape": ""}):
                with self.assertRaisesRegex(ValueError, "Missing tape binding"):
                    check(track, dict(legacy, binding=value), common.digest)
            self.assertEqual(trusted.call_count, 2)
        with patch.object(Path, "is_symlink", lambda p: p == track), self.assertRaises(ValueError):
            series.TrainingTape.check_path(track)

    def test_both_real_training_loops_forward_their_writer(self):
        # Fixed records and counters stand in for all sampling and optimization.
        loc = self.root / "paired"
        reg = self.root / "reg.json"
        reg.write_bytes(b"{}")
        deck = NS(weak={}, i=0, observe=Mock(), retries=[], used_short=0)
        model = dummy_learner()
        name = "test-train-ёж"
        current = [dict(name=name)]
        saved = []

        def snapshot(path, learner, deck, seen, used, size, *, initial, writer):
            prefix = writer.binding(path.parent / "train.jsonl", size)
            saved.append(prefix)
            path.write_bytes(prefix.encode())

        def next_batch(learner, *args):
            learner.commands += 4
            learner.updates += 1
            deck.i += 1
            return [dict(r, name=name, actual_return=1., grpo_group=deck.i, grpo_member=i)
                    for i, r in enumerate(group(deck.i)["rides"])]

        def freeze(net, dest):
            dest.write_bytes(b"stub")

        with (patch.multiple(paired, CourseDeck=Mock(return_value=deck), event=Mock(), collect_wave=next_batch, REG=reg),
              patch.object(paired.course, "training_summary", lambda rows: dict(commands=len(rows))),
              patch.multiple(paired.trainer, snapshot=snapshot, freeze=freeze)):
            _, _, summary = paired.fit_block(model, loc, (current, [], []), 42, {}, 8)
        self.assertEqual(len(saved), 2)
        self.assertIn(b"\\u0451", (loc / "train.jsonl").read_bytes())
        self.assertEqual(saved[-1], common.digest(loc / "train.jsonl"))
        self.assertEqual(summary["tape_sha256"], saved[-1])
        saved.clear()

        def stats(rows):
            return dict(commands=len(rows), successes=len(rows), episodes=len(rows))

        with (patch.multiple(series, BUDGET=4, collect=next_batch, Deck=Mock(), train_pool=Mock(),
                             event=Mock(), summarize=stats, register=lambda f, *a: common.save(f / "registered.json", {}),
                             snapshot=snapshot, freeze=freeze),
              patch.object(torch.cuda, "get_device_name", return_value="stub")):
            root, _ = series.train_block(dummy_learner(), current, [], 1, 0, self.root, "unit")
        self.assertIn("ёж".encode(), (root / "train.jsonl").read_bytes())
        self.assertEqual(saved, [common.digest(root / "train.jsonl")])
        self.assertEqual(common.read(root / "train-result.json")["tape_sha256"], saved[0])


class SharedDrivers(Fixture):
    def procedure(self, file, score, stop=None):
        here = self.root / str(len(list(self.root.iterdir())))
        out = here / "origin"
        marker = here / "target"
        prior = here / "prior"
        prior.mkdir(parents=True)
        (prior / "complete.json").write_bytes(b"{}")
        direct, winner = "origin-direct-0", "alternative"
        programs = {direct: "base", winner: "other"}
        rows = {"check.json": {"registration": "ok"}, "admission.json": {"check": "ok"},
                "nominations.json": {"nominees": programs}}
        window = NS(COLUMNS="original", limit="limited", diff="new")
        calls, done = [], []
        course = NS(register=lambda p, v: done.append(v))
        cpu = NS(cuda=NS(is_available=lambda: True), set_num_threads=Mock())
        head = functions(folder(103) / "service_head_training.py", ["run_service_candidates"])
        head.HERE, head.course, head.torch = here, course, cpu
        head.OUT, head.diff, head.limited = None, "old", None
        head.read, head.digest = lambda p: rows[p.name], lambda p: "ok"

        def run(tag, point, budget, seed):
            self.assertEqual((window.COLUMNS, head.OUT, head.diff, head.limited), ("changed", out, "new", "limited"))
            calls.append((tag, point, budget, seed))
            if len(calls) == stop:
                marker.write_bytes(b"stop")
            return dict(dev=score, origin=tag, stage=int(tag == winner and budget > 1), budget=budget)

        head.online = run
        entry = functions(file, ["main"], head=head, window=window, HERE=here, OUT=out, PREVIOUS="prior",
                          ONLINE_COLS="changed", ONLINE=(1, 2, 3), TARGET=marker, SEED=9, register=Mock(),
                          nominate=Mock(), read=head.read, digest=head.digest, torch=cpu, course=course, patch=patch)
        entry.main()
        self.assertEqual((head.OUT, head.diff, head.limited, window.COLUMNS), (None, "old", None, "original"))
        return calls, done

    def test_all_twenty_procedures_and_old_reference(self):
        names = [Path(p).name for p, pin in json.loads((HERE / "sources.json").read_bytes())["sources"].items()
                 if "E-0103/" in p and "after" in pin and not p.endswith("service_head_training.py")]
        self.assertEqual(len(names), 20)
        before = SRC / "before/service_bias48.py"
        for score, stop, count in [(48, None, 6), (49, None, 10), (49, 2, 2), (49, 7, 7)]:
            old = self.procedure(before, score, stop)
            self.assertEqual((len(old[0]), len(old[1])), (count, int(stop is None)))
            for name in names:
                with self.subTest(name=name, score=score, stop=stop):
                    self.assertEqual(self.procedure(folder(103) / name, score, stop), old)

    def test_shared_scoring_fixed_actions_cache_and_disagreement(self):
        class FakeRide:
            def __init__(self, _, target, exact):
                assert exact
                self.commands = ""
                self.target = target

            def view(self):
                return len(self.commands) % 2

            def step(self, action):
                self.commands += str(action)
                return len(self.commands) == self.target.length

            def record(self):
                return dict(commands=self.commands)

        calls = []

        def predict(net, views):
            calls.append((net, views))
            return [np.array([.5, .5] if v else [0., 1.]) for v in views]

        def predict_j(api, model, views):
            self.assertEqual(api, "j")
            return predict(model, views)

        pairs = [("toy", NS(source=str(n), length=n, direct=True)) for n in (1, 3)]
        context = dict(s=NS(check=gen.require, pack=gen.pack), j=NS(predict=predict_j),
                       forward=predict, math=math, hashlib=hashlib)
        cases = []
        for directory in (SRC / "before", folder(113)):
            standard = functions(directory / "score113.py", ["rides"], **context)
            transfer = functions(directory / "jscore113.py", ["rides"], sc=standard, **context)
            cases.extend([(standard.rides, ()), (transfer.rides, ("j",))])
        fake = {"lessons113": NS(Ride=FakeRide), "grpo113": NS(summary=lambda rows: len(rows))}
        with patch.dict(sys.modules, fake):
            ref = cases[0][0]("model", pairs)
            self.assertEqual([x["commands"] for x in ref["traces"]], ["1", "101"])
            self.assertEqual((ref["unique_views"], ref["ties"]), (2, 1))
            for fn, args in cases:
                for fixed in (None, ref["traces"]):
                    calls.clear()
                    self.assertEqual(fn(*args, "model", pairs, fixed), ref)
                    self.assertEqual(calls, [("model", [0]), ("model", [1]), ("model", [])])
                bad = copy.deepcopy(ref["traces"])
                bad[1]["commands"] = "111"
                with self.assertRaisesRegex(ValueError, "disagrees"):
                    fn(*args, "model", pairs, bad)


check_cases(sys.modules[__name__])
