"""Регрессии по ревью 12 декабря. Нет оптимизации политики и новых оценочных заездов."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import extension
import night
import rollout_values
import transfer_nominees as shared
import verify_series as audit
from protocol import HERE, course, digest, read

LEADER = HERE / read(HERE/"pause-20261212-1410/receipt.json")["reference"]


class ReviewTests(unittest.TestCase):
    def test_exact_cache_only(self):
        score = read(LEADER/"summary.json")
        cfg = score["config"]
        with patch.object(night, "initialize", side_effect=AssertionError):
            self.assertEqual(night.run_locked(cfg, None, None, None), score)
            for change in (dict(temperature=.5), dict(learning_rate=.0001), dict(starts_per_batch=4),
                           dict(source_weights="different"), dict(budget=999999, temperature=.5)):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    night.run_locked(dict(cfg, **change), None, None, None)

    def test_summary_itself_checked_even_when_config_file_matches(self):
        score = read(LEADER/"summary.json")
        def fake(path):
            if path == LEADER/"summary.json":
                return dict(score, config=dict(score["config"],temperature=.5))
            return read(path)
        with patch.object(night, "read", fake), self.assertRaisesRegex(ValueError, "summary.json"):
            night.run_locked(score["config"], None, None, None)

    def simulate(self, module, hit):
        # Use the real queue and thresholds, but no CUDA, writes or real candidates.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            target = root/"verified-target.json"
            (root/"primary-complete.json").touch()
            if hit == 0:
                target.touch()
            calls = []
            def fake(cfg, *args):
                calls.append(cfg)
                return dict(config=cfg, dev=50 if len(calls)==hit else 49, stage=30, skills=[5]*6, bumps=.1)
            def local(path):
                if not path.is_relative_to(root):
                    self.assertEqual(path.name, "nomination.json")
                    return {"nominee":{"weights":"mock", "sha256":"mock"}}
                return read(HERE/path.relative_to(root))
            def sha(path):
                return digest(HERE/path.relative_to(root) if path.is_relative_to(root) else path)
            check = Mock(side_effect=lambda *_:target.touch())
            save = Mock()
            with (patch.multiple(module, HERE=root, read=local, digest=sha, run=fake, save=save, verify_candidate=check),
                  patch.object(sys, "argv", ["driver.py"]), patch.object(course, "register"),
                  patch.object(extension, "publish"), patch.object(extension, "configure_pools", return_value=({},{}))):
                module.main()
            self.assertEqual(len(calls), hit)
            self.assertEqual(check.call_count, int(hit>0))
            save.assert_not_called()

    def test_primary_stops_immediately(self):
        for hit in (0,1,39,40,51):
            with self.subTest(hit=hit):
                self.simulate(night, hit)

    def test_nested_extensions_stop_on_either_member_of_pair(self):
        # At a flat 49 the two transfers, four variants and reserve consume 2+16+12+2 calls.
        for hit in (0,1,2,3,4,8,11,12,17,18,19,30,31,32):
            with self.subTest(hit=hit):
                self.simulate(extension, hit)

    def test_failed_replay_never_certifies(self):
        for n, dev in ((99,50),(100,49),(100,51)):
            with (patch.object(night,"replay_dev",return_value=dict(dev=dev,n=n)),
                  patch.object(night,"save") as save, self.assertRaises(ValueError)):
                night.verify_candidate({},dict(dev=50))
            save.assert_not_called()

    def test_forged_skill_even_with_forged_totals(self):
        score = read(LEADER/"summary.json")
        ids = {"stage":{row["name"] for row in course.bank("stage")}}
        rides = read(LEADER/"stage/rides.json")
        bad = next(row for row in rides if row["name"]=="c95-stage-s4-014")
        self.assertEqual(bad["status"], "BROKEN")
        bad["qualified"] = True
        score["stage"] += 1
        score["skills"][3] += 1
        with (patch.object(audit, "read", side_effect=lambda p:rides if p.name=="rides.json" else read(p)),
              self.assertRaisesRegex(ValueError, bad["name"])):
            audit.evaluate(LEADER, score, ids)

    def test_wrong_skill_breakdown(self):
        score = read(LEADER/"summary.json")
        score["skills"][0] += 1
        score["skills"][1] -= 1
        ids = {"stage":{row["name"] for row in course.bank("stage")}}
        with self.assertRaisesRegex(ValueError, "skill counts"):
            audit.evaluate(LEADER, score, ids)

    def test_prefix_rejects_even_terminal_last_command(self):
        env = Mock()
        env.step.side_effect = [(0.,False),(1.,True)]
        with self.assertRaisesRegex(ValueError, "command 2"):
            rollout_values.replay_prefix(env, "213")
        self.assertEqual([x.args[0] for x in env.step.call_args_list], [2,1])

    def test_budget_then_nominee_with_original_hash_check(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(shared, "HERE", Path(root)))
        point = read(LEADER/"summary.json")
        nominees = {"A": point, "B": point}
        def run(origin, path, budgets):
            return [dict(dev=49,budget=budgets[0])]
        with patch.object(shared,"transfer",side_effect=run) as transfer:
            outcomes = shared.transfer_nominees(nominees,(4096,16384),lambda p:LEADER)
            self.assertEqual([(v["budget"],v["origin"]) for v in outcomes],
                             [(4096,"A"),(4096,"B"),(16384,"A"),(16384,"B")])
            self.assertEqual(transfer.call_count,4)
            with self.assertRaises(ValueError):
                shared.transfer_nominees({"A":dict(weights="bad")},(4096,),lambda p:LEADER)
            self.assertEqual(transfer.call_count,4)
        with patch.object(shared,"transfer",return_value=[dict(dev=50)]) as transfer:
            self.assertIsNone(shared.transfer_nominees(nominees,(4096,16384),lambda p:LEADER))
            transfer.assert_called_once()

    def test_completed_target_blocks_even_first_nominee(self):
        with tempfile.TemporaryDirectory() as td, patch.object(shared,"HERE",Path(td)), \
                patch.object(shared,"transfer") as transfer:
            (Path(td)/"verified-target.json").touch()
            self.assertIsNone(shared.transfer_nominees({"A":{}},(4096,),self.fail))
            transfer.assert_not_called()

    def test_replay_isolation_and_source_pins(self):
        import runtime
        from protocol import source_hashes, expected_registration
        self.assertEqual(Path(runtime.__file__).resolve(), HERE.parent/"E-0095/runtime.py")
        self.assertEqual(source_hashes(), expected_registration()["sources"])
        script = """
import sys
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import run, study, runtime, series
for m in (runtime,series):
    if Path(m.__file__).parent.name!='historical':raise AssertionError(m.__file__)
with patch.object(study.trainer,'replay_sources',return_value={}):
    for module in (study,run):
        try:module.prepare()
        except ValueError:pass
        else:raise AssertionError("Wrong modules accepted")
"""
        subprocess.run([sys.executable,"-B","-c",script,str(HERE.parent/"E-0099")],check=True)

    def test_prefix_inputs_match_physical_replay_with_and_without_optimization(self):
        script = """
import sys, json, hashlib
sys.path.insert(0,sys.argv[1])
from unittest.mock import patch
import first_visit_student_v2 as student
import numpy as np
def unrelated_bank():
    return dict(action=[],reward=[],grids=[],geometry=[],local=[]),dict(single=student.torch.eye(8)),{}
with patch.object(student.teacher,"load",side_effect=unrelated_bank):
    data,targets,tables,ids=student.load()
tasks={r["task_id"]:r for r in student.read(student.FOLDER/"train.json")["native"]}
digest=hashlib.sha256()
for i,tid in enumerate(ids):
    case=student.read(student.FORKS/"cases"/(tid+".json"))
    env=student.course.CourseRide(tasks[tid])
    for cmd in case["prefix"]:
        if env.step(int(cmd))[1]: raise ValueError(tid)
    cells,geo,local=student.encode(env.view())
    grid=np.zeros((student.SIDE,student.SIDE),np.uint8)
    grid[:cells.shape[0],:cells.shape[1]]=cells
    for k,expected in zip(("grids","geometry","local"),(grid,geo,local)):
        x=data[k].right[i]
        if not np.array_equal(x,expected): raise ValueError((tid,k))
        digest.update(x.tobytes())
digest.update(targets["exit"].numpy().tobytes())
print(json.dumps([len(ids),digest.hexdigest()]))
"""
        def run(*flags):
            return json.loads(subprocess.check_output([sys.executable,"-B",*flags,"-c",script,str(HERE)]))
        result = run()
        self.assertEqual(result[0],34)
        self.assertEqual(run("-O"),result)


if __name__=="__main__":
    unittest.main()
