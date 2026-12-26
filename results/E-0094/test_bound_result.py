import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import series


class BoundRun(unittest.TestCase):
    def test_reject_different_method_and_seed(self):
        with patch.object(series,"command",side_effect=AssertionError("No training")), patch.object(series,"finish"):
            with self.assertRaisesRegex(ValueError,"registered request"):
                series.train("C94-200-Q","ppo",200,seed=9405)

    def test_verify_selected_weights_and_dev(self):
        run="C94-200-Q"
        self.assertEqual(series.verified_result(run)["selected"],"step-131072")
        read=series.read
        for file,key,value in [("config.json","method","ppo"),("config.json","seed",9405),
                               ("result.json","selected","step-262144")]:
            def tampered(path):
                original=read(path)
                return dict(original,**{key:value}) if path==series.RUNS/run/file else original
            with self.subTest(change=key),patch.object(series,"read",side_effect=tampered),self.assertRaises(ValueError):
                series.verified_result(run)

    def test_completed_child_needs_no_parent_receipt(self):
        import train
        original="C94-200-Q"
        run=original+"-SYNTHETIC"
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            reg=root/"registrations"
            reg.mkdir()
            out=root/"runs"/run
            out.mkdir(parents=True)
            (root/"runs/C94-BASE").mkdir()
            shutil.copyfile(series.RUNS/"C94-BASE/subsets.json",root/"runs/C94-BASE/subsets.json")
            source=series.RUNS/original
            for pattern in ("*.pt","*-dev.jsonl","initial-dev.json","checkpoints.json"):
                for p in source.glob(pattern):
                    shutil.copyfile(p,out/p.name)
            request=series.read(series.REG/(original+".json"))
            cfg=series.read(source/"config.json")
            code=series.registered_sources(run)
            registration=reg/(run+".json")
            series.write(registration,dict(request,run=run,logical_run=run,retry_of=None,source_sha=code))
            series.write(out/"config.json",dict(cfg,run=run,code=code))
            result=series.read(source/"result.json")
            hashes={p["tag"]:series.sha(out/(p["tag"]+".pt")) for p in result["checkpoints"]}
            binding=dict(registration=series.sha(registration),config=series.sha(out/"config.json"),weights=hashes)
            with patch.multiple(series,REG=reg,RUNS=root/"runs"),patch.object(series,"finish"), \
                    patch.object(series,"command",side_effect=AssertionError("Do not retrain")):
                train.publish_result(out,result,binding)
                self.assertFalse((out/"checkpoint-binding.json").exists())
                self.assertEqual(series.train(run,"q",200),run)
                (out/(result["selected"]+".pt")).write_bytes(b"unrelated")
                with self.assertRaisesRegex(ValueError,"checkpoint binding"):
                    series.train(run,"q",200)
