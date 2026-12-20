import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import choose_snapshot as select
from common import log


class SharedDevSelection(unittest.TestCase):
    def test_equal_counts_use_identical_maps(self):
        names=("shared","long","short")
        reference={name:dict(success=True) for name in names}
        with tempfile.TemporaryDirectory() as tmp, patch.object(select,"RUNS",Path(tmp)), \
                patch.object(select,"reference",return_value=reference):
            for phase,steps in (("fast",(4,100,0)),("slow",(5,0,1))):
                folder=select.RUNS/phase
                folder.mkdir()
                tape=folder/"episodes.jsonl"
                for name,length in zip(names,steps):
                    log(tape,dict(name=name,steps=length,success=length>0))
                select.save(folder/"summary.json",dict(success=2,episodes_sha256=select.sha(tape)))
            winner,counts,steps,shared=select.rank_snapshots(("fast","slow"))
            self.assertEqual(counts,{"fast":2,"slow":2})
            self.assertEqual(shared,{"shared"})
            self.assertEqual(steps,{"fast":4,"slow":5})
            self.assertEqual(winner,"fast")


    def test_wrong_update_cannot_be_nominated(self):
        phase="P04c"
        dev=select.bank("dev")
        self.assertEqual(select.verified_manifest(phase,dev)["phase"],phase)
        old=select.read(select.RUNS/"P04a/manifest.json")
        original=select.read
        for bad in (old,dict(old,phase=phase)):
            def different(path):
                return bad if path==select.RUNS/phase/"manifest.json" else original(path)
            with patch.object(select,"read",side_effect=different),self.assertRaisesRegex(ValueError,"manifest"):
                select.verified_manifest(phase,dev)


    def test_truncated_or_repeated_training_update_is_rejected(self):
        import analyze
        phases=analyze.checked_updates()
        self.assertEqual(sum(map(len,phases.values())),select.read(select.HERE/"budget.json")["N"])
        long=phases["P03"]
        for bad in (long[:-1],long[:-1]+long[-2:-1],long[1:]+long[:1]):
            with patch.object(analyze,"lines",side_effect=[phases["P01p"],phases["P01s"],bad]), \
                    self.assertRaisesRegex(ValueError,"P03"):
                analyze.checked_updates()

    def test_valid_length_does_not_authenticate_a_training_update(self):
        import analyze
        folder=select.RUNS/"P01p/u-0001"
        real=select.read(folder/"metrics.json")
        self.assertEqual(len(analyze.checked_batch(folder,real,set())),32)
        bad=dict(real,success=real["success"]+1)
        with self.assertRaisesRegex(ValueError,"counters"):
            analyze.checked_batch(folder,bad,set())
        with self.assertRaisesRegex(ValueError,"artifact"):
            analyze.checked_batch(folder,dict(real,actor_sha256="wrong"),set())
        read_log=analyze.lines
        def swapped(path):
            entries=read_log(path)
            if path==select.RUNS/"P01p/updates.jsonl":
                entries[-1]=bad
            return entries
        with patch.object(analyze,"lines",side_effect=swapped),self.assertRaisesRegex(ValueError,"log differs"):
            analyze.checked_updates()

    def test_packaging_compares_complete_pass_statistics(self):
        import package
        summary={"train":{"passes":{"2":{"gained":12345}}}}
        actual={"passes":{"2":{"gained":544}}}
        with patch.object(package,"checked_updates",return_value={}),patch.object(package,"dev_report",return_value={}), \
                patch.object(package,"training_report",return_value=(actual,[])),self.assertRaisesRegex(ValueError,"Training report"):
            package.checked_manifest(summary)

    def test_valid_hash_for_wrong_winner_is_not_enough(self):
        import devrun
        expected=select.verified_selection()
        self.assertEqual(devrun.frozen_source("P05"),select.HERE/expected["weights"])
        other=next(p for p in expected["all_scores"] if p!=expected["phase"])
        path=select.scheduled_source(other)
        fake=dict(expected,phase=other,weights=str(path.relative_to(select.HERE)),sha256=select.sha(path))
        original=select.read
        def swapped(p):
            return fake if p==select.HERE/"selection.json" else original(p)
        with patch.object(select,"read",side_effect=swapped),self.assertRaisesRegex(ValueError,"dev winner"):
            devrun.frozen_source("P05")


if __name__=="__main__":
    unittest.main()
