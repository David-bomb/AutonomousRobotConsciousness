"""Проверки продолжения, отбора и обновления отчёта без новых заездов."""
from pathlib import Path
import importlib
import json
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

import night
import family_report as report
from protocol import HERE, course, digest, read, save
import service_by_groups48 as single
import service_countpool49 as pooled
from resume_guard import resume_state
import torch


class ResumeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = dict(method="grpo", group=4, origin="fixture", seed=1, starts_per_batch=1)
        self.parent = self.root/"runs"/night.key(self.cfg)
        self.parent.mkdir(parents=True)
        self.tape = self.parent/"groups.jsonl"

    def test_no_restart_in_any_driver(self):
        for driver, width in [(night,1),(single,1),(pooled,16)]:
            config = dict(self.cfg,starts_per_batch=width)
            current = dict(config,budget=4096)
            if driver is not night:
                current["planned_groups"] = 16
            requested = dict(config, **(dict(budget=8192) if driver is night else dict(planned_groups=32)))
            path = self.parent/"4096"
            save(path/"summary.json",dict(config=current,groups=16,commands=4100,updates=32))
            save(path/"config.json",dict(config=current))
            self.tape.write_bytes(b"previous\n")
            with self.subTest(driver=driver.__name__), patch.object(driver,"HERE",self.root), \
                    patch.multiple(night,HERE=self.root,initialize=Mock(side_effect=AssertionError),
                                   baseline=Mock(side_effect=AssertionError),event=Mock(side_effect=AssertionError)):
                with self.assertRaisesRegex(ValueError,"Missing state.pt"):
                    driver.run_locked(requested,None,None,None)
                self.assertEqual(self.tape.read_bytes(),b"previous\n")
                self.assertEqual({p.name for p in self.parent.iterdir()},{"4096","groups.jsonl"})

    def test_empty_and_uncredited_are_different(self):
        cfg = dict(self.cfg,budget=12)
        self.assertIsNone(resume_state(self.parent,cfg))
        self.tape.write_bytes(b"partial")
        with self.assertRaisesRegex(ValueError,"Missing state.pt"):
            resume_state(self.parent,cfg)
        self.assertEqual(self.tape.read_bytes(),b"partial")
        self.tape.write_bytes(b"")
        save(self.parent/"progress.json",dict(groups=1,commands=4,updates=2,budget=4))
        with self.assertRaisesRegex(ValueError,"Missing state.pt"):
            resume_state(self.parent,cfg)

    @patch("resume_guard.check_group")
    @patch("resume_guard.training_rows",return_value={"stub":{}})
    def test_tape_progress_weights_and_frozen_budget(self,rows,check):
        first = dict(group=1,task="stub",commands=8,updates=2,rides=[dict(steps=2,commands="11")]*4)
        line = json.dumps(first).encode()+b"\n"
        self.tape.write_bytes(line+b"partial")
        net = dict(x=torch.tensor(42.))
        state = dict(groups=1,commands=8,updates=2,tape=len(line),net=net,
                     adam={},rng=(),cpu=[],cuda=[],schedule={},history={},elapsed=0)
        torch.save(state,self.parent/"state.pt")
        previous = dict(self.cfg,budget=6)
        folder = self.parent/"6"
        save(folder/"config.json",dict(config=previous))
        torch.save(dict(state=net),folder/"weights.pt")
        summary = dict(config=previous,commands=8,updates=2,groups=1,weights=digest(folder/"weights.pt"))
        save(folder/"summary.json",summary)
        cfg = dict(self.cfg,budget=12)
        self.assertEqual(resume_state(self.parent,cfg)["commands"],8)
        for field, value in (("groups",2),("updates",3),("commands",9),("commands",7)):
            save(folder/"summary.json",dict(summary,**{field:value}))
            with self.subTest(field=field,value=value),self.assertRaises(ValueError):
                resume_state(self.parent,cfg)
        save(folder/"summary.json",summary)
        for diff in [dict(tape=len(line)-1),dict(net=dict(x=torch.tensor(41.))),dict(branch="other")]:
            torch.save(dict(state,**diff),self.parent/"state.pt")
            with self.assertRaises(ValueError):
                resume_state(self.parent,cfg)
        torch.save(state,self.parent/"state.pt")
        save(self.parent/"progress.json",dict(groups=2,commands=9,updates=3,budget=12))
        with self.assertRaisesRegex(ValueError,"predates"):
            resume_state(self.parent,cfg)
        self.assertEqual(self.tape.read_bytes(),line+b"partial")

    def test_saved_score_without_artifacts_never_nominated(self):
        cfg = dict(self.cfg,budget=4)
        folder = self.parent/"4"
        save(folder/"config.json",dict(config=cfg))
        save(folder/"summary.json",dict(config=cfg,commands=4,dev=49,weights="missing"))
        with patch.object(night,"HERE",self.root),self.assertRaises(FileNotFoundError):
            night.run_locked(cfg,None,None,None)

    def test_stored_score_including_tiebreakers(self):
        path = HERE/read(HERE/"pause-20261212-1410/receipt.json")["reference"]
        score = read(path/"summary.json")
        for field, value in [("bumps",0),("dev",49),("weights","stale"),("dev_status",{})]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                night.checked_score(path,dict(score,**{field:value}))


class ReportingTests(unittest.TestCase):
    def test_phase_sources_from_published_files(self):
        pins = read(HERE/"phase-code-revision.json")["registrations"]
        phases = read(HERE/"phase-roster.json")[221:239]
        self.assertEqual(set(pins), {Path(marker).parent.name for _, marker, _ in phases})
        with patch.object(course.previous, "checked_save", side_effect=AssertionError):
            for _, marker, script in phases:
                path = HERE/Path(marker).parent/"registration.json"
                with self.subTest(phase=path.parent.name):
                    spec = read(path)
                    spec["driver"] = digest(HERE/script)
                    spec["code"] = {name: digest(HERE/name) for name in spec["code"]}
                    course.register(path, spec)
                    with self.assertRaises(ValueError):
                        course.register(path, dict(spec, seed=0))
                    with self.assertRaises(ValueError):
                        course.register(path, dict(spec, driver="stale"))
                    self.assertEqual(digest(path), pins[path.parent.name])

    @unittest.skipUnless((HERE/"post176/eachnativefull").is_dir(),
                         "Для вызова драйверов нужен локальный архив учебных данных E-0103")
    def test_pending_registration_changes_only_source_hashes(self):
        pins = read(HERE/"phase-code-revision.json")["registrations"]
        folders = {Path(p).parent.name:script for _,p,script in read(HERE/"phase-roster.json")[221:239]}
        self.assertEqual(set(pins), set(folders))
        with patch.object(course.previous,"checked_save",side_effect=AssertionError):
            for name, script in folders.items():
                path = HERE/name/"registration.json"
                with self.subTest(phase=name):
                    with patch.object(course,"register",wraps=course.register) as register:
                        importlib.import_module(Path(script).stem).register()
                        register.assert_called_once()
                        self.assertEqual(register.call_args.args[0],path)
                        current = register.call_args.args[1]
                    with self.assertRaises(ValueError):
                        course.register(path,dict(current,seed=0))
                    with self.assertRaises(ValueError):
                        course.register(path,dict(current,code=dict(current["code"],**{"night.py":"wrong"})))
                    self.assertEqual(digest(path),pins[name])

    def test_phase_reads_each_cached_pair_once(self):
        with tempfile.TemporaryDirectory() as name, patch.multiple(report,HERE=Path(name),CARD=Path(name)), \
                patch.object(report,"read",wraps=report.read) as fetch:
            cfg = dict(method="grpo",group=4,origin="fixture",seed=1)
            rides=[dict(name=r["name"],status="EMPTY",success=0,steps=1,commands="1")
                   for r in course.assess_rows("dev")]
            stages=[dict(name=r["name"],status="EMPTY",success=0,steps=1,commands="1",stage=r["stage"],
                         qualified=False) for r in course.bank("stage")]
            base=Path(name)/"baselines/fixture-1"
            def cohort(folder,split,rows):
                save(folder/split/"rides.json",rows)
                (folder/"weights.pt").write_bytes(b"fake")
                save(folder/split/"plan.json",dict(greedy=True,weights=digest(folder/"weights.pt"),
                                                    ids=[r["name"] for r in rows]))
            cohort(base,"dev",rides)
            score=dict(dev=0,dev_status={"EMPTY":100},stage=0,skills=[0]*6,weights=digest(base/"weights.pt"))
            save(base/"summary.json",score)
            with patch.dict(os.environ,E0103_PHASE_REPORT="defer"):
                for i in range(1,6):
                    folder = Path(name)/"runs/demo"/str(i)
                    summary=dict(config=cfg,commands=4*i,groups=i,**score)
                    save(folder/"summary.json",summary)
                    cohort(folder,"dev",rides)
                    cohort(folder,"stage",stages)
                    course.append(folder.parent/"groups.jsonl",dict(group=i,varying=False,commands=4*i,
                                  rides=[dict(actual_return=0,commands="1",steps=1)]*4))
                    course.append(Path(name)/"events.jsonl",dict(summary,folder=f"runs/demo/{i}",event="measured"))
                    save(folder/"tape-audit.json",dict(train=dict(commands=4*i,varied=0,groups=i),
                            stages=summary["skills"],dev_failures=summary["dev_status"],new=[],lost=[]))
                    save(folder/"reward-profile.json",{})
                    report.publish()
                fetch.assert_not_called()
            with patch.object(report,"group_prefixes",wraps=report.group_prefixes) as recount:
                report.publish()
                recount.assert_called_once()
            self.assertEqual(fetch.call_count,11)  # 5 summaries, 5 audits and one common baseline
            output=Path(name)/"E-0103-blocks.md"
            original=output.read_bytes()
            self.assertEqual(original.decode().count("| GRPO |"),5)
            cache=folder/"tape-audit.json"
            saved=read(cache)
            for edit in (dict(new=["0"]),dict(lost=["1"]),dict(train=dict(saved["train"],varied=1))):
                save(cache,dict(saved,**edit))
                with self.assertRaisesRegex(ValueError,"raw tapes"):
                    report.publish()
                self.assertEqual(output.read_bytes(),original)

            fake=[1,0,0,0,0,0]
            save(cache,dict(saved,stages=fake))
            save(folder/"summary.json",dict(summary,skills=fake,stage=1))
            ledger=Path(name)/"events.jsonl"
            entries=course.lines(ledger)
            entries[-1].update(skills=fake,stage=1)
            ledger.write_text("".join(json.dumps(r)+"\n" for r in entries),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"skill counts"):
                report.publish()
            self.assertEqual(output.read_bytes(),original)

    def test_bad_tape_blocks_summary(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(night,"checked_score"), \
                patch.object(report,"audit",side_effect=ValueError):
            with self.assertRaises(ValueError):
                night.finish_block(Path(tmp),{})
            self.assertFalse((Path(tmp)/"summary.json").exists())

    def test_equal_weight_and_gradients(self):
        from service_grouprecall49 import objective_check
        for width in (4,16,32):
            with self.subTest(width=width):
                self.assertLess(objective_check(width)["max_error"],1e-10)
