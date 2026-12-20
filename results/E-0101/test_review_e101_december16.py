"""Проверки E-0094–E-0101 на синтетических состояниях, без доступа к закрытым картам."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import course
import block_restore
import open_stage
import qualify
import series_driver
from episodes import penalty
from matrix import candidate_names


class ResumeChecks(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)

    def test_identical_commands_cannot_support_a_new_penalty(self):
        spec=spec_from_file_location("study94",course.HERE.parent/"E-0094/series.py")
        series=module_from_spec(spec)
        spec.loader.exec_module(series)
        def records(run,tag):
            return {str(i):dict(w=10,h=10,success=0,steps=200,stale=100,
                                penalty=penalty(200,20,run)) for i in range(100)}
        with patch.object(series,"records",records),patch.object(series,"read",return_value=dict(selected="x")):
            result=series.decision("base","curve","curve")
        self.assertEqual(result["before"],result["after"])
        self.assertFalse(result["supports"])

    def test_repeat_failure_preserves_every_tape(self):
        for i in range(3):
            (self.root/"train.jsonl").write_bytes(bytes([i]))
            open_stage.archive_interruption(self.root)
        self.assertEqual(sorted(p.read_bytes() for p in self.root.glob("interrupted-*.jsonl")),[b"\0",b"\1",b"\2"])

    def test_all_transfer_paths_recount_dev_before_registration(self):
        import families,group_curriculum,hindsight,q_service,service_course
        read=course.read
        exists=Path.exists
        cases=[
            (group_curriculum,"grpo-adaptive-distance","grpo-mixed-normal",dict(score=3)),
            (families,"grpo-families","grpo-mixed-normal",dict(score=3)),
            (hindsight,"q-replay-control","q-mixed-normal",dict(collisions=.69)),
            (q_service,"q-service-adaptive","q-mixed-normal",dict(collisions=.69)),
            (service_course,"reinforce-service-course","reinforce-mixed-low",dict(collisions=.69))]
        for module,target,arm,change in cases:
            def altered(path):
                return dict(read(path),**change) if path==course.HERE/arm/"result.json" else read(path)
            def present(path):
                return path!=course.HERE/target/"result.json" and exists(path)
            with self.subTest(target=target),patch.object(Path,"exists",present), \
                    patch.object(course,"read",side_effect=altered),patch.object(module,"read",side_effect=altered), \
                    patch.object(module,"register",side_effect=AssertionError("registered before validation")), \
                    patch.object(module,"learner_for",side_effect=AssertionError("loaded before validation")), \
                    self.assertRaisesRegex(ValueError,"score or collision rate"):
                module.main(*(["grpo"] if module is families else []))

    def test_transfer_uses_original_tie_order_after_validation(self):
        for method,rate in (("grpo","low"),("q","low"),("reinforce","normal")):
            with self.subTest(method=method):
                chosen=course.transfer_parent(method)
                self.assertEqual(chosen,course.read(course.HERE/f"{method}-mixed-{rate}/result.json"))
        row=dict(eligible=True,score=1,collisions=.2)
        with patch.object(course,"verified_result",side_effect=lambda name:dict(row,name=name)):
            self.assertEqual(course.transfer_parent("grpo")["name"],"grpo-mixed-normal")

    def test_direct_donor_restore_rejects_a_neighbouring_block(self):
        import shutil
        import series
        source=course.E100/"block-006"
        folder=self.root/"E-0100/block-006"
        folder.mkdir(parents=True)
        files=("state.pt.gz","train.jsonl","weights.pt","plan.json","result.json")
        for name in files:
            shutil.copyfile(source/name,folder/name)
        with patch.object(series,"apply_state") as apply:
            series.restore(folder/"state.pt.gz",None)
            apply.assert_called_once()
            apply.reset_mock()
            for names in (("state.pt.gz",),files):
                for name in names:
                    shutil.copyfile(source.parent/"block-005"/name,folder/name)
                with self.assertRaises(ValueError):
                    series.restore(folder/"state.pt.gz",None)
            apply.assert_not_called()

    def test_grpo_transfer_uses_the_selected_parent(self):
        import __main__
        import series
        import shutil
        def selected(arm):
            return course.read(course.HERE/f"grpo-mixed-{arm}/result.json")
        source=selected("low")
        other=selected("normal")
        folder=self.root/"E-0101"/Path(source["weights"]).parent
        folder.mkdir(parents=True)
        files=("state.pt.gz","train.jsonl","weights.pt","plan.json","short-maps.json","train-result.json")
        for name in files:
            shutil.copyfile((course.HERE/source["weights"]).parent/name,folder/name)
        with patch.object(__main__,"CourseDeck",course.CourseDeck,create=True),patch.object(series,"apply_state") as apply:
            series.restore(folder/"state.pt.gz",None,expected_weights=source["sha256"])
            apply.assert_called_once()
            apply.reset_mock()
            with self.assertRaises(ValueError):
                series.restore(folder/"state.pt.gz",None,expected_weights=other["sha256"])
            shutil.copyfile((course.HERE/other["weights"]).parent/"state.pt.gz",folder/"state.pt.gz")
            with self.assertRaises(ValueError):
                series.restore(folder/"state.pt.gz",None,expected_weights=source["sha256"])
            apply.assert_not_called()

    def test_checkpoint_is_bound_to_arm_plan_initial_network_and_tape(self):
        import random
        import shutil
        import series
        base=self.root/"E-0102"
        folder=base/"scratch/b01"
        course.save(folder/"plan.json",dict(seed=123,lr=0.0001))
        track=folder/"train.jsonl"
        track.write_bytes(b'{"name":"train-a","steps":2,"commands":"12","status":"SUCCESS","success":1}\n')
        rows=[dict(name="train-a")]
        deck=SimpleNamespace(current=rows,prior=[],variants=[])
        net=course.torch.nn.Linear(2,1)
        learner=SimpleNamespace(net=net,optim=course.torch.optim.Adam(net.parameters()),commands=2,updates=1,
            target=None,replay=[],cursor=0,credit=0,last_loss=0.,baseline=0.,rng=random.Random(4))
        weights=block_restore.initial_weights(net.state_dict())
        checkpoint=folder/"state.pt.gz"
        with patch.object(course.torch.cuda,"get_rng_state",return_value=None):
            series.snapshot(checkpoint,learner,deck,{"train-a"},2,track.stat().st_size,initial=weights)
        learner.commands=learner.updates=0
        def restore(path):
            block_restore.resume_block(path,learner,rows,[],2,variants=[])
        with patch.object(block_restore,"apply_state") as apply, patch.object(series,"apply_state",apply):
            sibling=base/"sarsa/b01"
            shutil.copytree(folder,sibling)
            with self.assertRaisesRegex(ValueError,"branch"):
                restore(sibling)
            original=track.read_bytes()
            track.write_bytes(original.replace(b"12",b"21"))
            with self.assertRaisesRegex(ValueError,"tape"):
                restore(folder)
            track.write_bytes(original+b"uncredited")
            course.save(folder/"plan.json",dict(seed=123,lr=0.0003))
            with self.assertRaisesRegex(ValueError,"plan"):
                restore(folder)
            course.save(folder/"plan.json",dict(seed=123,lr=0.0001))
            with patch.object(learner,"net",course.torch.nn.Linear(2,1)),self.assertRaisesRegex(ValueError,"weights"):
                restore(folder)
            apply.assert_not_called()
            restore(folder)
            apply.assert_called_once()
            apply.reset_mock()
            track.write_bytes(original)
            series.freeze(net,folder/"weights.pt")
            declared=course.digest(folder/"weights.pt")
            course.save(folder/"train-result.json",dict(sha256=declared,state_sha256=course.digest(checkpoint)))
            series.restore(checkpoint,learner,expected_weights=declared)
            apply.assert_called_once()
            apply.reset_mock()
            with self.assertRaises(ValueError):
                series.restore(checkpoint,learner,expected_weights="wrong")
            apply.assert_not_called()

    def test_truncated_and_stale_states_never_reach_learner(self):
        path=self.root/"train.jsonl"
        tape=b'{"name":"train-a","steps":2,"commands":"12","status":"SUCCESS","success":1}\n'
        rows=[dict(name="train-a")]
        state=dict(records_size=len(tape),local=2,commands=5,updates=8,covered={"train-a"},
                   weights={"x":course.torch.tensor(1)},deck=SimpleNamespace(current=rows,prior=[],variants=[],
                   retries=[(1,"train-a","b1/2","EMPTY",2,1)],used_short=0))
        learner=SimpleNamespace(commands=3,updates=7,net=course.torch.nn.Linear(2,1))
        course.save(self.root/"plan.json",dict(method="grpo"))
        state["binding"]=block_restore.checkpoint_binding(
            self.root,block_restore.initial_weights(learner.net.state_dict()),block_restore.sha256(tape).hexdigest())
        args=(self.root,learner,rows,[],2)
        with patch.object(block_restore,"load_state",return_value=state), \
                patch.object(block_restore,"apply_state") as apply:
            for content in (None,tape[:-1],tape.replace(b"12",b"19")):
                if content is not None:
                    path.write_bytes(content)
                with self.subTest(content=content),self.assertRaises(ValueError):
                    block_restore.resume_block(*args)
                apply.assert_not_called()
                self.assertEqual(path.read_bytes() if path.exists() else None,content)
            path.write_bytes(tape)
            weights=self.root/"weights.pt"
            course.torch.save(dict(state=state["weights"]),weights)
            receipt=dict(commands=2,updates=1,successes=1,episodes=1,sha256=course.digest(weights),
                         retry=1,short_draws=0,unique_seen=["train-a"])
            course.save(self.root/"retry.json",state["deck"].retries)
            for change in (dict(commands=8192),dict(updates=200),dict(sha256="other"),dict(retry=999999)):
                course.save(self.root/"train-result.json",dict(receipt,**change))
                with self.subTest(change=change),self.assertRaises(ValueError):
                    block_restore.resume_block(*args,variants=[])
            course.save(self.root/"train-result.json",receipt)
            course.save(self.root/"retry.json",[[1,"train-b","b1/2","EMPTY",2,1]])
            with self.assertRaisesRegex(ValueError,"retry"):
                block_restore.resume_block(*args,variants=[])
            course.save(self.root/"retry.json",state["deck"].retries)
            with patch.dict(state,weights={"x":course.torch.tensor(42)}),self.assertRaisesRegex(ValueError,"tensors"):
                block_restore.resume_block(*args,variants=[])
            apply.assert_not_called()
            block_restore.resume_block(*args,variants=[])
            apply.assert_called_once()

    def test_grpo_resume_uses_all_candidates_in_order_before_opening_bank(self):
        for name in candidate_names("grpo"):
            path=self.root/name/"weights.pt"
            path.parent.mkdir()
            path.write_bytes(name.encode())
            course.save(path.parent/"dev/result.json",dict(episodes=100,successes=4,bump_rate=.1))
            course.save(path.parent/"result.json",dict(eligible=True,weights=f"{name}/weights.pt",
                                                       sha256=course.digest(path),score=4,collisions=.1))
        dest=self.root/"official/grpo"
        with patch.object(series_driver,"HERE",self.root),patch.object(qualify,"HERE",self.root), \
                patch.object(qualify,"dev_result",lambda path,weights:course.read(path/"result.json")), \
                patch.object(qualify,"assess_rows") as bank:
            records,chosen=qualify.selection("grpo")
            self.assertEqual(chosen["name"],candidate_names("grpo")[0])
            decision=dict(threshold_reached=True,total=100,weights=chosen["sha256"])
            course.save(dest/"decision.json",decision)
            for candidates,winner in (([],chosen),(records,records[-1]),(records,dict(chosen,name="sarsa-only"))):
                course.save(dest/"nomination.json",dict(candidates=candidates,nominee=winner,validation=qualify.VALID_HASH))
                for attempt in (lambda:series_driver.completed_decision("grpo"),lambda:qualify.official("grpo")):
                    with self.assertRaisesRegex(ValueError,"nomination"):
                        attempt()
            bank.assert_not_called()
            course.save(dest/"nomination.json",dict(candidates=records,nominee=chosen,validation=qualify.VALID_HASH))
            bank.return_value=[dict(name=str(i),grid=["AB"],family="fixture",fuel=1,health=3) for i in range(100)]
            signature=course.digest(dest/"nomination.json")
            for i,row in enumerate(bank.return_value):
                ride=course.CourseRide(course.enriched(row))
                ride.step(1 if i<50 else 0)
                course.save(dest/"rides"/f"{i:03}.json",dict(ride.record(),nomination_sha256=signature))
            self.assertEqual(series_driver.completed_decision("grpo"),decision)
            self.assertTrue(qualify.official("grpo"))
            path=dest/"rides/000.json"
            course.save(path,dict(course.read(path),nomination_sha256="different"))
            with self.assertRaisesRegex(ValueError,"nomination"):
                series_driver.completed_decision("grpo")
            (dest/"decision.json").unlink()
            (dest/"nomination.json").unlink()
            bank.reset_mock()
            with self.assertRaisesRegex(ValueError,"Missing original"):
                qualify.official("grpo")
            bank.assert_not_called()
            self.assertFalse((dest/"nomination.json").exists())

    def test_missing_evaluation_plan_is_never_regenerated_from_a_result(self):
        import series
        weights=self.root/"weights.pt"
        weights.write_bytes(b"weights")
        maps=[dict(name=str(i)) for i in range(16)]
        course.save(self.root/"result.json",dict(qualified=16,episodes=16,weights="stale"))
        for evaluator in (lambda:series.evaluate(None,maps,self.root,"id",weights,"Валидация этапа"),
                          lambda:course.trainer.evaluate(None,maps,"log-v1",self.root,"demo"),
                          lambda:course.evaluate(None,maps,self.root,weights)):
            with self.assertRaisesRegex(ValueError,"Missing original"):
                evaluator()
            for name in ("registered.json","plan.json"):
                self.assertFalse((self.root/name).exists())

    def test_partial_evaluation_and_joint_result_substitution(self):
        weights=self.root/"weights.pt"
        weights.write_bytes(b"weights")
        row=dict(name="stage",grid=["AB"],fuel=1,health=3,family="fixture")
        course.save(self.root/"plan.json",dict(weights=course.digest(weights),ids=["stage"],greedy=True))
        ride=course.CourseRide(course.enriched(row))
        ride.step(1)
        record=ride.record()
        course.save(self.root/"rides.json",[record])
        with patch.object(course,"note"):
            stats=course.evaluate(None,[row],self.root,weights)
        self.assertEqual(stats["successes"],1)
        for records,change in (([],{}),([record,record],{}),([record],dict(qualified=0)),
                               ([dict(record,status="EMPTY",success=0)],dict(successes=0))):
            course.save(self.root/"rides.json",records)
            course.save(self.root/"result.json",dict(stats,**change))
            with self.assertRaises(ValueError):
                course.evaluate(None,[row],self.root,weights)

    def test_score_and_collision_tie_break_come_from_the_rides(self):
        weights=self.root/"candidate/weights.pt"
        result=weights.parent/"dev/result.json"
        course.save(result,dict(episodes=100,successes=2,bump_rate=.4))
        weights.write_bytes(b"frozen")
        info=dict(eligible=True,weights="candidate/weights.pt",sha256=course.digest(weights),
                  score=2,collisions=.4)
        def verify(data):
            block_restore.check_candidate(self.root,weights.parent,data,lambda p,w:course.read(p/"result.json"))
        verify(info)
        for change in (dict(score=99),dict(collisions=.1),dict(eligible=False),dict(sha256="other")):
            with self.subTest(change=change),self.assertRaises(ValueError):
                verify(dict(info,**change))
