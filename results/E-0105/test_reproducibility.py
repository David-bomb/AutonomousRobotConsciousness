"""Fast checks of causal controls and the independent-run comparison. No episodes."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from cuda_profile import HERE, guard
from repeat import label_for


def read(name):
    return json.loads((HERE/name).read_bytes())


def hashed(name):
    return hashlib.sha256((HERE/name).read_bytes()).hexdigest()


class Evidence(unittest.TestCase):
    def test_micro_controls(self):
        names = ("legacy","cudnn","strict")
        rows = [read(f"probe/{mode}/result.json") for mode in names]
        for mode in names:
            spec = read(f"probe/{mode}/config.json")
            self.assertEqual(spec["code"],hashed("probe.py"))
            self.assertEqual(spec["cuda"],hashed("cuda_profile.py"))
            self.assertEqual(spec["trials"],20)
        self.assertEqual(len({x["first_batch"] for x in rows}),1)
        self.assertEqual(len({x["loss"]["first"] for x in rows}),1)
        for layer in "012":
            name = "layers."+layer+".weight"
            for field in ("input","grad_output","kernel"):
                self.assertEqual(len({x["isolated"][layer][field] for x in rows}),1)
            self.assertGreater(rows[0]["grads"][name]["unique"],1)
            self.assertGreater(rows[0]["isolated"][layer]["weight"]["unique"],1)
            for record in rows[1:]:
                self.assertEqual(record["isolated"][layer]["weight"]["unique"],1)
        for record in rows[1:]:
            for field in ("grads","weights"):
                self.assertTrue(all(x["unique"]==1 for x in record[field].values()))
        self.assertEqual(read("probe/strict/config.json")["config"],read("registration.json")["device"])

    def test_effect_on_sampling(self):
        spec = read("trace/config.json")
        self.assertEqual(spec["source"],hashed("trace.py"))
        self.assertEqual(spec["registration"],hashed("registration.json"))
        baseline = read("trace/legacy.json")
        strict = read("trace/strict.json")
        self.assertEqual(set(baseline["waves"][0]["different"]),{"weights","adam"})
        self.assertNotEqual(*[r["selected"] for r in baseline["first"]["command"]["trials"]])
        self.assertEqual(strict["first"],{})
        self.assertEqual(len(strict["waves"]),spec["max_waves"])
        self.assertTrue(all(not w["different"] for w in strict["waves"]))

    def test_archives(self):
        report = read("historical.json")
        self.assertEqual(report["source"],hashed("history.py"))
        self.assertEqual(report["pools"],31)
        self.assertEqual(report["divergence"]["command"],13061)
        self.assertIsNone(report["blocks"][0]["first_different_pack_of_maps"])
        self.assertTrue(report["sixth"]["same_returns"])
        for row in report["blocks"]:
            for name in ("E102","E104"):
                self.assertEqual(row[name]["episodes"],row[name]["coverage_stop"])
        self.assertEqual([report["dev"][k]["wins"] for k in ("E102","E104")],[23,3])

    def test_immutable_output(self):
        self.assertEqual(label_for("seed-95002"),"repeat-seed-95002")
        for value in ("../A","../B","C:/tmp","a\\b","", "x." ):
            with self.assertRaises(ValueError):
                label_for(value)
        # Synthetic paths only. The guard must reject a forbidden name before any I/O.
        for value in ("maze/datasets/any","E-0020/x","owner-test-local/x","x/validation/x"):
            with self.assertRaises(PermissionError):
                guard("open",(str(HERE/value),"rb",0))

    def test_one_changed_byte_fails(self):
        from verify import same_file
        with tempfile.TemporaryDirectory() as tmp:
            roots = [Path(tmp)/label for label in ("A","B")]
            for root in roots:
                root.mkdir()
                (root/"waves.jsonl").write_bytes(b"0001\n")
            self.assertEqual(same_file(roots,"waves.jsonl"),roots[0]/"waves.jsonl")
            (roots[1]/"waves.jsonl").write_bytes(b"0002\n")
            with self.assertRaises(ValueError):
                same_file(roots,"waves.jsonl")

    def test_profile_enforced(self):
        from cuda_profile import require_strict
        from types import SimpleNamespace
        from unittest.mock import patch
        import os
        gpu = SimpleNamespace(are_deterministic_algorithms_enabled=lambda:True,
            is_deterministic_algorithms_warn_only_enabled=lambda:False,
            backends=SimpleNamespace(cudnn=SimpleNamespace(deterministic=True,benchmark=False,allow_tf32=False),
                                     cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False))))
        with patch.dict(os.environ,{"CUBLAS_WORKSPACE_CONFIG":":4096:8"}):
            require_strict(gpu)
            gpu.backends.cudnn.deterministic=False
            with self.assertRaises(RuntimeError):
                require_strict(gpu)
            gpu.backends.cudnn.deterministic=True
            del os.environ["CUBLAS_WORKSPACE_CONFIG"]
            with self.assertRaises(RuntimeError):
                require_strict(gpu)


if __name__=="__main__":
    unittest.main()
