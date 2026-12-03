"""Regression checks on copies of already recorded trips; these tests generate no episodes."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import combined_credit_confirmation as c


class ConfirmationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = c.HERE/"terminal-confirmation/combined-credit"
        cls.spec, cls.reg = c.registration(cls.out)
        cls.records = c.rows(cls.spec)
        cls.row, cls.bank = next((r,b) for r,b in cls.records if c.log_path(cls.out,r).is_file())
        cls.pair = c.read(c.log_path(cls.out,cls.row))

    def test_labels_and_maps_are_bound_to_each_trip(self):
        valid = c.check_pair(self.pair,self.spec,self.reg,self.row,self.bank)
        self.assertEqual(set(valid), {0,self.spec["winner"]})
        with self.assertRaisesRegex(ValueError,"pair registration or map"):
            c.check_pair(self.pair,self.spec,self.reg,dict(self.row,health=self.row["health"]+1),self.bank)
        for mutate in ("registration","policy","payload","swap","missing"):
            p=deepcopy(self.pair);runs=p["runs"];candidate=str(self.spec["winner"])
            if mutate=="registration":p["context"]["registration"]="0"*64
            if mutate=="policy":runs[candidate]["provenance"]["policy"]=runs["0"]["provenance"]["policy"]
            if mutate=="payload":runs["0"]["trip"]["steps"]+=1
            if mutate=="swap":runs["0"],runs[candidate]=runs[candidate],runs["0"]
            if mutate=="missing":del runs[candidate]
            with self.subTest(mutate),self.assertRaises(ValueError):
                c.check_pair(p,self.spec,self.reg,self.row,self.bank)

    def test_legacy_bytes_and_replay_receipt_are_mandatory(self):
        with TemporaryDirectory() as temp:
            out=Path(temp)
            originals=c.legacy_files(self.out,self.row,self.spec)
            for idx,data in originals.items():
                (out/f"{self.row['name']}.{idx}.json").write_bytes(data)
            record=[(self.row,self.bank)]
            with self.assertRaisesRegex(ValueError,"Legacy replay must be committed"):
                c.preflight(out,self.spec,self.reg,record)
            self.assertEqual(len(c.preflight(out,self.spec,self.reg,record,replay=True)),1)
            (out/f"{self.row['name']}.0.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError,"Historical input differs"):
                c.preflight(out,self.spec,self.reg,record,replay=True)
            (out/f"{self.row['name']}.0.json").unlink()
            with self.assertRaisesRegex(ValueError,"Incomplete legacy pair"):
                c.preflight(out,self.spec,self.reg,record,replay=True)

    def test_changed_registration_and_unregistered_resource_stop(self):
        with TemporaryDirectory() as temp:
            out=Path(temp)
            (out/"selection.json").write_bytes((self.out/"selection.json").read_bytes())
            changed=deepcopy(self.spec);changed["local"]["survey/walk-grammar-rank.npz"]="0"*64
            c.immutable(out/"verified-v2/registration.json",changed)
            for n in self.spec["legacy_inputs"]:
                for idx,_ in c.roles(self.spec):
                    f=f"{n}.{idx}.json";(out/f).write_bytes((self.out/f).read_bytes())
            with self.assertRaisesRegex(ValueError,"registration differs"):
                c.registration(out)
        with c.registered_inputs(self.spec):
            with self.assertRaisesRegex(ValueError,"Unregistered runtime dependency"):
                (c.HERE/"pause.md").read_bytes()

    def test_replay_does_not_schedule_new_maps(self):
        report=c.read(self.out/"verified-v2/verified-replay.json")
        self.assertEqual(set(report["pairs"]),set(self.spec["legacy_inputs"]))
        missing={r["name"] for r,_ in self.records if not c.log_path(self.out,r).exists()}
        self.assertEqual({job[2]["name"] for job in c.preflight(self.out,self.spec,self.reg,self.records)},missing)
        self.assertEqual(c.preflight(self.out,self.spec,self.reg,self.records,replay=True),[])


if __name__=="__main__":
    unittest.main()
