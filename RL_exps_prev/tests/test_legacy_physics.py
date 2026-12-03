"""Regression checks on the original SARSA, E-0012 and RL80 experiment records."""
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch
import zlib

from maze import learning
from maze.sarsa import Sarsa

ROOT = Path(__file__).resolve().parents[1]


class HistoricalSarsa(unittest.TestCase):
    def test_every_validation_row(self):
        folder = learning.RESULTS / "run-02"
        report = learning.read(folder / "training.json")
        checkpoint = learning.read(folder / "policy.json")
        expected = next(c["maps"] for c in report["validation"] if c["epoch"] == checkpoint["epoch"])
        observed = learning.evaluate(Sarsa(checkpoint["values"]), learning.load_split("val"))
        self.assertEqual(observed, expected)


class CorpusPhysics(unittest.TestCase):
    def test_archived_certificate(self):
        from neural_rl.corpus_study import audit
        with sqlite3.connect(audit.DB.as_uri()+"?mode=ro", uri=True) as db:
            blob, = db.execute("SELECT data FROM geoms WHERE split='train' AND idx=0").fetchone()
        record = json.loads(zlib.decompress(blob))[0]
        name = record["source"].splitlines()[0]
        level, actual = audit.replay(record, name)
        self.assertEqual(actual.health, record["proof"]["final_health"])
        wrong = audit.Environment(level, health_period=2)
        for a in record["moves"]:
            wrong.step(tuple(audit.Move)[int(a)])
        self.assertNotEqual(wrong.health, actual.health)

    def test_wait_has_its_own_budget(self):
        try:
            import torch
        except ImportError:
            self.skipTest("E-0012 verification requires PyTorch")
        from neural_rl.corpus_study import verify
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with patch.object(verify, "OUT", folder), patch.object(verify, "FOLDER", folder):
                expired = time.monotonic()-1
                with self.assertRaises(TimeoutError):
                    verify.wait_ready(expired)
                (folder/"audit-summary.json").write_text('{"all_splits":true}', encoding="utf8")
                (folder/"training-results.md").touch()
                (folder/"final-results.md").touch()
                verify.wait_ready(expired)


class CombinationResume(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("RL80 requires the project environment with PyTorch")
        path = str(ROOT/"results/diplom-rl80")
        with patch.object(sys, "path", [path, *sys.path]):
            import combination_trials as runner
        cls.runner = runner
        cls.lock, cls.key, cls.spec, groups = runner.freeze(persist=False)
        cls.row = next(r for r in groups[1] if r["name"] == "joint-transfer-9167302-H1-08")
        cls.record = runner.data.read(runner.OUT/"rows"/(cls.row["name"]+".json"))

    def test_historical_and_new_records_are_bound_to_their_registration(self):
        t = self.runner
        path = t.OUT/"rows"/(self.row["name"]+".json")
        self.assertEqual(t.checked_row(path,self.row,self.lock,self.key,self.spec),self.record)
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/path.name
            changed = dict(self.record, tier="H4")
            p.write_text(json.dumps(changed), encoding="utf8")
            with self.assertRaises(ValueError):
                t.checked_row(p,self.row,self.lock,self.key,self.spec)
            p.write_text(json.dumps(self.record,indent=4), encoding="utf8")
            with self.assertRaises(ValueError):
                t.checked_row(p,self.row,self.lock,self.key,self.spec)
            new = dict(self.record,lock=self.key,health_period=1)
            p.write_text(json.dumps(new), encoding="utf8")
            self.assertEqual(t.checked_row(p,self.row,self.lock,self.key,self.spec),new)
            p.write_text(json.dumps(dict(new,health_period=2)), encoding="utf8")
            with self.assertRaises(ValueError):
                t.checked_row(p,self.row,self.lock,self.key,self.spec)

    def test_ordinary_replay_precedes_freeze_and_detects_wrong_physics(self):
        t = self.runner
        code = self.lock["order"][0]
        checkpoint = (t.OUT/code/"model.pt").read_bytes()
        result = self.record["results"][code]
        actual = t.check_episode(self.row,checkpoint,result,1)
        self.assertEqual((actual["outcome"],actual["steps"]),("BROKEN",454))
        with self.assertRaises(ValueError):
            t.check_episode(self.row,checkpoint,result,2)
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            samples=[[dict(self.row,name=tier,tier=tier) for tier in ("H1","H2","H3","H4")]]
            for c in self.lock["order"]:
                (folder/c).mkdir()
                (folder/c/"model.pt").write_bytes((t.OUT/c/"model.pt").read_bytes())
            def stored(_,row,*args):
                return dict(self.record,map=row["name"],tier=row["tier"])
            with patch.object(t,"OUT",folder), patch.object(t,"freeze",return_value=(self.lock,self.key,self.spec,samples)), \
                 patch.object(t,"checked_row",side_effect=stored), patch.object(t,"check_episode",side_effect=ValueError("replay failed")):
                with self.assertRaisesRegex(ValueError,"replay failed"):
                    t.finalize()
            self.assertFalse(any((folder/f).exists() for f in ("model.pt","frozen.json","replay.json")))

    def test_dev_resume_checks_ablation_and_physics(self):
        t=self.runner
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/"dev").mkdir()
            (folder/"model.pt").write_bytes(b"fixture")
            path=folder/"dev"/(self.row["name"]+".json")
            rec=dict(map=self.row["name"],geometry=self.row["geometry"],outcome="BROKEN",
                     health_period=1,evaluation="dev",registration=self.key,
                     model_sha256=t.digest(folder/"model.pt"))
            with patch.object(t.data,"rows",return_value=[self.row]):
                for altered in (dict(rec,evaluation="ablated"),dict(rec,health_period=2)):
                    path.write_text(json.dumps(altered),encoding="utf8")
                    with self.assertRaises(ValueError):
                        t.physical(folder,"dev",None,health_period=1,registration=self.key)
                path.write_text(json.dumps(rec),encoding="utf8")
                t.physical(folder,"dev",None,health_period=1,registration=self.key)
            self.assertEqual(t.data.read(folder/"dev.json")["episodes"],[rec])
