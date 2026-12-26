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


    def test_e97_redirects_only_the_output_folder(self):
        # log_sarsa patches HERE for its own outputs. The archive belongs to E-0096.
        registry=read(trainer.ARCHIVE/"legacy-blocks.json")["blocks"]
        runs=[(name,pin) for name,pin in registry.items() if name.startswith("E-0097/")]
        self.assertEqual(len(runs),4)
        with patch.object(trainer,"HERE",trainer.ARCHIVE.parent/"E-0097"):
            for name,pin in runs:
                folder=trainer.ROOT/"results"/name
                path=folder/"registered.json"
                def fixture(p):
                    return {"seed":95002} if p==path else read(p)
                hashes={path:pin["registration"],folder/"state.pt.gz":pin["state"]}
                with self.subTest(block=name),patch.object(trainer,"read",side_effect=fixture), \
                        patch.object(trainer,"digest",side_effect=hashes.__getitem__):
                    trainer.check_plan(path,pin["inputs"])

    def test_existing_block_binds_the_reward_banks_and_order(self):
        current=[dict(name=f"c96-train-a{i}",grid=["AB"]) for i in range(2)]
        prior=[dict(name="c96-train-b",grid=["AB"])]
        with tempfile.TemporaryDirectory() as name, patch.object(trainer,"resume_block") as resume:
            folder=Path(name)
            learner=SimpleNamespace(updates=2)
            plan=trainer.training_plan(current,prior,"log-v1",2,95002,95014)
            trainer.save(folder/"registered.json",plan)
            trainer.save(folder/"train-result.json",{})
            for rows,review,reward in ((current[::-1],prior,"log-v1"),(current,[],"log-v1"),
                    (current,prior,"excess-v1"),([dict(r,grid=["A.B"]) for r in current],prior,"log-v1")):
                with self.subTest(rows=rows,review=review,reward=reward), self.assertRaises(ValueError):
                    trainer.train(learner,rows,review,1,0,folder,reward,"fixture")
            with patch.object(trainer,"BUDGET",1), self.assertRaises(ValueError):
                trainer.train(learner,current,prior,1,0,folder,"log-v1","fixture")
            resume.assert_not_called()
            trainer.train(learner,current,prior,1,0,folder,"log-v1","fixture")
            resume.assert_called_once()
