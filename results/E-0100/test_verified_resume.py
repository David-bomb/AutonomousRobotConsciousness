"""Сохранённая SARSA. Ни CUDA, ни выбор новых действий не нужны."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import open_stage as run


class VerifiedResume(unittest.TestCase):
    def test_historical_progress_without_calling_the_network(self):
        with patch.object(run.previous,"checked_save",side_effect=run.checkpoints.checked_summary), \
                patch.object(run.checkpoints,"apply_state",side_effect=AssertionError), \
                patch.object(run,"assess",side_effect=AssertionError),patch.object(run,"train_block",side_effect=AssertionError), \
                patch.object(run,"save",side_effect=AssertionError):
            pools,sets=run.banks()
            status=run.continue_series(None,pools,{k:sets[k] for k in ("p1","p2","p3")},run.initial_state())
            self.assertEqual((status["block"],status["stop"]),(6,"passed"))

    def test_missing_plan_and_insufficient_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            with patch.object(run.checkpoints,"load_state") as load,self.assertRaisesRegex(ValueError,"Missing block plan"):
                run.checked_block(path,None,{})
            load.assert_not_called()
        folder=run.HERE/"block-001"
        state=run.checkpoints.load_state(folder/"state.pt.gz")
        plan=run.read(folder/"plan.json")
        state.update(local=1,commands=plan["commands_before"]+1)
        with patch.object(run.checkpoints,"load_state",return_value=state),self.assertRaisesRegex(ValueError,"budget"):
            run.checked_block(folder,state["deck"],plan)
