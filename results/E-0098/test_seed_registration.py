"""Проверка регистрации до первого шага SARSA, без запуска обучения."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from study import read, trainer


class SeedTest(unittest.TestCase):
    def test_seed_given_to_deck_and_recorded_separately(self):
        self.assertEqual([trainer.deck_seed_for(t, i) for t,i in [(1,0),(2,0),(2,1),(2,2)]],
                         [95014,95024,95025,95026])
        current = [dict(name="c96-train-fixture")]
        with tempfile.TemporaryDirectory() as tmp, patch.object(trainer,"event"), \
                patch.object(trainer,"Deck",side_effect=StopIteration) as deck:
            for seed in (95002,95003):
                folder = Path(tmp)/str(seed)
                args = (SimpleNamespace(updates=0),current,[],2,2,folder,"log-v1","fixture")
                with self.assertRaises(StopIteration):
                    trainer.train(*args, model_seed=seed, deck_seed=95026)
                deck.assert_called_with(current,[],95026,False)
                saved = read(folder/"registered.json")
                self.assertEqual((saved["model_seed"],saved["deck_seed"]),(seed,95026))
                with self.assertRaises(ValueError):
                    trainer.train(*args, model_seed=seed, deck_seed=95027)
                with self.assertRaises(ValueError):
                    trainer.train(*args, model_seed=seed+1, deck_seed=95026)
