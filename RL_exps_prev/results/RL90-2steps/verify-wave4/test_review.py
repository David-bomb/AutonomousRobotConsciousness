"""Run normally and with -O to verify state transitions on an actual archived recording."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import review


class TraceTests(unittest.TestCase):
    def test_replay_calls_step_and_rejects_modified_transition(self):
        bank = review.DIP / "results/E-0016/data/dev.jsonl"
        row = json.loads(bank.read_bytes().splitlines()[0])
        board = review.Board(row)
        source = review.RUN / "wave4-control"
        count = 0
        step = review.Trip.step

        def counted(trip, move):
            nonlocal count
            count += 1
            return step(trip, move)

        with patch.object(review.Trip,"step",counted):
            final = review.trace(board,source,"dev",review.SEALS[4])["final"]
        self.assertGreater(count,0)
        self.assertEqual(count,final["steps"])
        relative = Path("dev") / (row["name"]+".jsonl.gz")
        original = gzip.decompress((source/relative).read_bytes()).splitlines()
        transition = json.loads(original[1])
        transition[11] = not transition[11]
        original[1] = json.dumps(transition).encode()
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / relative
            target.parent.mkdir()
            target.write_bytes(gzip.compress(b"\n".join(original)+b"\n"))
            with self.assertRaisesRegex(ValueError,"transition"):
                review.trace(board,Path(tmp),"dev",review.SEALS[4])


if __name__ == "__main__":
    unittest.main()
