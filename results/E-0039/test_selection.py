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


if __name__=="__main__":
    unittest.main()
