"""Длина блока, шаги оптимизатора и неизменный выбор последнего снимка."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import verify
from common import save, digest


class RegisteredPair(unittest.TestCase):
    def test_stage_score_cannot_come_from_result_alone(self):
        root=verify.HERE/"scratch/b02"
        folder=root/"stage"
        rows=verify.course.bank("stage")
        read=verify.read
        self.assertEqual(verify.checked_assessment(folder,rows,root/"weights.pt",legacy=True)["successes"],12)
        for name,bad in (("result.json",dict(successes=101)),("plan.json",dict(weights="changed"))):
            def altered(path):
                return dict(read(path),**bad) if path==folder/name else read(path)
            with self.subTest(name=name),patch.object(verify,"read",side_effect=altered),self.assertRaises(ValueError):
                verify.checked_assessment(folder,rows,root/"weights.pt",legacy=True)

    def test_budget_and_two_epochs_include_partial_minibatches(self):
        # Eight 1024-command waves. Each epoch has 21 full batches and a remainder.
        rows=[dict(grpo_group=step+i,grpo_member=j,steps=32,name=f"train-{i}",actual_return=0.)
              for step in range(0,8192,1024) for i in range(8) for j in range(4)]
        plan=dict(initial_updates=0,budget=8192,current=[f"train-{i}" for i in range(8)])
        stats=dict(commands=8192,updates=352)
        self.assertEqual(verify.check_budget(rows,plan,stats,0,0),0)
        extra=[dict(r,grpo_group=r["grpo_group"]+8192) for r in rows[:32]]
        for tape,change in ((rows+extra,dict(commands=9216,updates=396)),(rows[:32],dict(commands=1024,updates=44)),(rows,dict(updates=0)),
                            (rows,dict(updates=351)),(rows[:-1],{})):
            with self.subTest(change=change),self.assertRaises(ValueError):
                verify.check_budget(tape,plan,dict(stats,**change),0,0)

    def test_retry_history_must_follow_actual_draws(self):
        block=verify.HERE/"scratch/b02"
        first=verify.read(block.parent/"b01/train-result.json")
        totals=dict(commands=first["commands"],updates=first["updates"])
        plan=verify.read(block/"plan.json")
        rows=verify.course.lines(block/"train.jsonl")
        stats=verify.read(block/"train-result.json")
        pools=[[dict(name=n) for n in plan[key]] for key in ("current","review","short")]
        def check(report=stats,weak=plan["initial_weak"]):
            return verify.check_sampling(block,rows,plan,report,pools,weak,totals,True)
        self.assertEqual(check()[2],139)
        for key in ("retry","short_draws","successes"):
            with self.subTest(key=key),self.assertRaises(ValueError):
                check(dict(stats,**{key:999999}))
        with self.assertRaisesRegex(ValueError,"initial retry"):
            check(weak={})
        records=verify.read(block/"retry.json")
        records[0][1]="wrong-map"
        with patch.object(verify,"read",return_value=records),self.assertRaisesRegex(ValueError,"retry history"):
            check()
        for row in rows[:32]:
            if row["grpo_group"]==rows[0]["grpo_group"]:
                row["name"]="wrong-map"
        with self.assertRaisesRegex(ValueError,"Wrong draw"):
            check()

    def test_commands_with_correct_length_and_an_impossible_finish(self):
        row=dict(name="train-demo",family="example",grid=["AB"],fuel=5,health=5,shortest=1)
        ride=verify.course.CourseRide(row)
        self.assertTrue(ride.step(1)[1])
        record=dict(ride.record(),grpo_group=0,grpo_member=0)
        verify.training_ride(record,row,1)
        for commands in ("9","0","10"):
            with self.subTest(commands=commands),self.assertRaises(ValueError):
                verify.training_ride(dict(record,commands=commands),row,1)

    def test_penultimate_checkpoint_rejected_even_with_matching_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"scratch"
            for label in ("b11","b12"):
                weight=root/label/"weights.pt"
                weight.parent.mkdir(parents=True)
                weight.write_bytes(label.encode())
                save(weight.parent/"train-result.json",dict(sha256=digest(weight)))
            prior=root/"b11/weights.pt"
            with self.assertRaises(ValueError):
                verify.last_weights(root,dict(path="scratch/b11/weights.pt",sha256=digest(prior)),12)
            self.assertEqual(verify.last_weights(root,dict(path="scratch/b12/weights.pt",sha256=digest(weight)),12),weight)
