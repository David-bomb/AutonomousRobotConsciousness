"""Regression checks on archived W9 data. No new episode is generated."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import evaluate_topology as evaluator
import prepare_wave9
import wave9_journals as journals


class SelectionJournalTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = journals.HERE
        for name in ("wave9-plan.json", "wave9-candidates.json", "first_combined.py", "wave9-journal-replay.json"):
            shutil.copyfile(self.source / name, self.root / name)
        for name in ("first-central", "development-seven", "fresh-seven-runs/wave4-0"):
            shutil.copytree(self.source / name, self.root / name)
        for module in (evaluator, journals, prepare_wave9):
            patcher = patch.object(module, "HERE", self.root)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_candidate_swap_rejected_at_all_entry_points(self):
        first = self.root / "first-central/first/1.jsonl"
        other = self.root / "first-central/combined/1.jsonl"
        first.write_bytes(other.read_bytes())
        for call in (lambda: evaluator.run(["1"], "first"), lambda: evaluator.compare("first"), prepare_wave9.decide):
            with self.subTest(call=call), self.assertRaisesRegex(ValueError, "Unverified journal row"):
                call()
        self.assertFalse((self.root / "wave9-decision.json").exists())

    def test_changed_bank_and_baseline_rejected(self):
        p = self.root / "development-seven/block-1.jsonl"
        original = p.read_bytes()
        p.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "Bank fingerprint mismatch"):
            evaluator.compare("first")
        p.write_bytes(original)
        baseline = self.root / "fresh-seven-runs/wave4-0/block-1.jsonl"
        rows = journals.read_jsonl(baseline)
        rows[0]["outcome"] = "BROKEN" if rows[0]["outcome"] == "SUCCESS" else "SUCCESS"
        baseline.write_text("\n".join(map(json.dumps, rows))+"\n",encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Unverified journal row"):
            evaluator.compare("first")

    def test_certified_partial_mixed_with_bound_records(self):
        maps, bank_hash = journals.bank("1")
        scoped = journals.scope("first", "1", bank_hash)
        rows = journals.read_jsonl(journals.journal_path("first","1"))[:3]
        rows[1].update(scoped)
        journals.validate(rows, maps, scoped, complete=False)
        for key in journals.SCOPE_FIELDS:
            bad = list(rows)
            bad[1] = dict(rows[1], **{key: "other"})
            with self.subTest(key=key), self.assertRaisesRegex(ValueError,"Wrong policy or bank"):
                journals.validate(bad,maps,scoped,complete=False)
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            journals.validate(rows,maps,scoped,complete=True)
        with self.assertRaisesRegex(ValueError,"Wrong episode"):
            journals.validate(rows[::-1],maps,scoped,complete=False)
        foreign = journals.read_jsonl(journals.journal_path("first", "2"))
        with self.assertRaisesRegex(ValueError, "Wrong episode"):
            journals.validate(foreign, maps, scoped, complete=True)

    def test_relabelled_tape_and_receipt_tampering_rejected(self):
        maps, bank_hash = journals.bank("1")
        binding = journals.scope("first", "1", bank_hash)
        foreign = [r|binding for r in journals.read_jsonl(journals.journal_path("combined","1"))]
        with self.assertRaisesRegex(ValueError,"Unverified journal row"):
            journals.validate(foreign,maps,binding,complete=True)
        receipt = self.root / "wave9-journal-replay.json"
        receipt.write_bytes(receipt.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError, "Untrusted"):
            journals.validate([],maps,binding,complete=False)

    def test_read_only_resume_and_historical_decision(self):
        with patch.object(journals,"scorer",side_effect=AssertionError("new episode attempted")):
            evaluator.run(["dev","1","2","3","4"], "first")
            prepare_wave9.decide()
        for name in ("wave9-decision.json","wave9/seal.json","wave9/selection.json"):
            self.assertEqual((self.root/name).read_bytes(), (self.source/name).read_bytes())


if __name__ == "__main__":
    unittest.main()
