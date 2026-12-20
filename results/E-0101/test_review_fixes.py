"""Регрессии по ревью. Только синтетические и учебные карты, без обучения."""
import copy
import io
import json
import random
import sys
import tempfile
import unittest
from collections import deque
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import course
import series as e95
from alternatives import PolicyLearner
from maze.environment import Environment, Status
from maze.interface import Move
from maze.levels import Level

def threshold_module():
    # Keep the two historical, separately authorised evaluator tests isolated.
    sys.path.insert(0,str(course.HERE.parent/"E-0020/evaluation"))
    import c94_threshold
    return c94_threshold


def native_minimum(level, limit):
    queue=deque([Environment(level, limit=limit)])
    seen=set()
    while queue:
        env=queue.popleft()
        key=(env.position,env.fuel,env.health,env.steps%2)
        if key in seen:
            continue
        seen.add(key)
        for move in Move:
            child=copy.copy(env)
            child.step(move)
            if child.status==Status.SUCCESS:
                return child.steps
            if child.status==Status.RUNNING:
                queue.append(child)
    return None


class ReviewFixes(unittest.TestCase):
    def test_resource_reference_matches_native_minimum(self):
        grids=("A.F..RB","A..B\n#F#R","A#B\n#FR","A...B\n#R#F#","A...B\n#F#R#")
        for grid in grids:
            for fuel in (1,2,3,7):
                for health in (1,2,4):
                    level=Level.parse(f"example\n{fuel} {health}\n{grid}")
                    with self.subTest(grid=grid,fuel=fuel,health=health):
                        self.assertEqual(course.shortest_finish(level,10,2),native_minimum(level,10))

    def test_required_service_reward_and_retry_share_length(self):
        row=next(r for r in course.bank("train") if r["name"]=="c95-train-s4-001")
        certificate=next(r for r in course.lines(course.HERE.parent/"E-0095/data/certificates.jsonl")
                         if r["name"]==row["name"])
        ride=course.CourseRide(row)
        for command in certificate["commands"]:
            ride.step(command)
        record=ride.record()
        self.assertEqual((row["shortest"],record["shortest"],record["steps"],record["actual_return"]),(23,29,29,1.))
        deck=course.CourseDeck([row],[],1,[])
        deck.observe([dict(record,steps=31)],"long")
        self.assertIn(row["name"],deck.weak)
        deck.observe([record],"optimal")
        self.assertNotIn(row["name"],deck.weak)

    def test_short_maps_reproduce_both_sarsa_resource_rules(self):
        row=dict(name="train-example",grid=["A......B"],fuel=1,health=1)
        inherited=course.short_map(row,101005,6,feasible=False)
        raised=course.short_map(row,101005,6,feasible=True)
        self.assertEqual(inherited["grid"],raised["grid"])
        self.assertEqual((inherited["fuel"],inherited["health"]),(1,1))
        length=raised["shortest"]
        self.assertEqual((raised["fuel"],raised["health"]),(length+1,(length+2)//2))

    def test_tape_resume_archives_only_uncredited_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tape=Path(tmp)/"train.jsonl"
            prefix=b"12345678\n"
            tail=b"abcde\n"
            tape.write_bytes(prefix+tail)
            course.restore_tape(tape,len(prefix))
            course.restore_tape(tape,len(prefix))
            self.assertEqual(tape.read_bytes(),prefix)
            self.assertEqual([p.read_bytes() for p in tape.parent.glob("uncredited-*")],[tail])
            with self.assertRaises(ValueError):
                course.restore_tape(tape,len(prefix)+1)
            course.restore_tape(tape,0)
            self.assertEqual(tape.read_bytes(),b"")

    def test_reinforce_loss_and_gradient_use_all_rows(self):
        for size in (1,17,48,49):
            param=course.torch.tensor(2.,requires_grad=True)
            learner=SimpleNamespace(cfg={"batch":size},method="reinforce",rng=random.Random(101),
                                    optim=Mock(),grad=Mock(),actor_loss=lambda part:param*sum(part)/len(part))
            PolicyLearner.fit(learner,[1.]*48+[50.],1)
            self.assertAlmostEqual(learner.last_loss,4.,places=5)
            self.assertAlmostEqual(param.grad.item(),2.,places=5)
            learner.grad.assert_called_once()

    def test_e95_recovers_only_a_verified_result(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(e95,"event") as event:
            dest=Path(tmp)
            weights=dest/"weights"
            weights.write_bytes(b"frozen")
            maps=[dict(name=str(i),grid=["AB"],family="fixture",fuel=1,health=3) for i in range(100)]
            purpose="Зачёт E-0020"
            hash_weights=e95.digest(weights)
            e95.register(dest,"V",purpose,dict(weights=hash_weights,seed=e95.SEED,device="cuda:0",
                maps=[r["name"] for r in maps],decision="Одна жадная поездка на каждой из 100 карт."))
            event.reset_mock()
            stream=dest/"rides.jsonl"
            for i,r in enumerate(maps):
                ride=e95.Ride(r)
                ride.step(1 if i<50 else 0)
                e95.append(stream,ride.record())
            e95.save(dest/"result.json",e95.evaluation_stats(e95.lines(stream),maps,purpose,weights,stream))
            for _ in range(2):
                result=e95.evaluate(None,maps,dest,"V",weights,purpose)
                self.assertEqual(result,dict(threshold_reached=True,total=100,weights=hash_weights))
                self.assertEqual(result,e95.read(dest/"decision.json"))
            event.assert_called_once()
            (dest/"decision.json").unlink()
            with stream.open("ab") as out:
                out.write(b" ")
            with self.assertRaises(ValueError):
                e95.evaluate(None,maps,dest,"V",weights,purpose)
            self.assertFalse((dest/"decision.json").exists())

    def test_e94_exposes_only_fixed_threshold(self):
        c94_threshold=threshold_module()
        with tempfile.TemporaryDirectory() as tmp, patch.object(c94_threshold.evaluate,"HERE",Path(tmp)):
            root=Path(tmp)
            registered=root/"frozen/c94-probe/registered.json"
            registered.parent.mkdir(parents=True)
            validation="1"*64
            registered.write_text(json.dumps({"spec":{"validation_sha256":validation}}))
            digest=c94_threshold.evaluate.sha
            binding=digest(registered.read_bytes())
            dest=root/"runs/c94-probe"
            dest.mkdir(parents=True)
            for score in (85,86):
                records=[dict(name=str(i),success=int(i<score),status="SUCCESS" if i<score else "EMPTY",
                              steps=1,commands=["EAST"]) for i in range(100)]
                tape=b"".join(c94_threshold.evaluate.encode(r) for r in records)
                (dest/"outcomes.jsonl").write_bytes(tape)
                e95.save(dest/"complete.json",dict(run="c94-probe",candidate="c94-probe",maps=100,score=score,
                         outcomes_sha256=digest(tape),registered_sha256=binding,validation_sha256=validation))
                self.assertIs(c94_threshold.threshold("c94-probe",binding,validation),score>=86)
            (dest/"outcomes.jsonl").write_bytes(tape+b" ")
            with self.assertRaises(ValueError):
                c94_threshold.threshold("c94-probe",binding,validation)

    def test_e94_suppresses_evaluator_output_before_driver_reads_decision(self):
        c94_threshold=threshold_module()
        output=io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, patch.object(c94_threshold.evaluate,"HERE",Path(tmp)), \
                patch.object(c94_threshold.evaluate,"run",side_effect=lambda *args:print("private summary")), \
                patch.object(c94_threshold,"threshold",return_value=False), redirect_stdout(output):
            decision=c94_threshold.public_decision("c94-probe","binding","validation")
        self.assertIs(decision,False)
        self.assertEqual(output.getvalue(),"")


if __name__=="__main__":
    unittest.main()
