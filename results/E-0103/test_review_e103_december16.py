"""Дообучение не запускается. Прерывания воспроизводятся только во временных каталогах."""
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
import family_report
import measure
import night
import objectives
from protocol import HERE, course, digest, read, save
import resume_program as dispatcher
import service_countpool49 as pooled
import service_wakeonline48 as projected
from tape_checks import check_group, check_ride
import verify_series


class TapeChecks(unittest.TestCase):
    def test_training_command_return_wins_spread_and_acceptance(self):
        row=dict(task_id="id",name="train-demo",family="example",grid=["AB"],fuel=5,health=5,
                 shortest=1,feasible_length=1)
        ride=course.CourseRide(row)
        self.assertTrue(ride.step(1)[1])
        win=ride.record()
        cfg=dict(group=4,method="dapo")
        entry=dict(group=1,task="id",updates=0,wins=4,varying=False,accepted=False,rides=[win]*4)
        check_group(entry,row,cfg,1,0)
        for key,value in (("accepted",True),("wins",3),("varying",True)):
            with self.subTest(key=key),self.assertRaises(ValueError):
                check_group(dict(entry,**{key:value}),row,cfg,1,0)
        for key,value in (("commands","9"),("commands","0"),("commands","10"),
                          ("actual_return",.96),("penalty",.04),("name","train-other")):
            bad=dict(win,**{key:value})
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):
                check_group(dict(entry,rides=[bad]+[win]*3),row,cfg,1,0)
        with self.assertRaises(ValueError):
            check_ride(dict(win,status="EMPTY",success=0,actual_return=0.),row)

    def test_dev_and_skill_edits_cannot_be_hidden_by_totals(self):
        folder=HERE/read(HERE/"pause-20261212-1410/receipt.json")["reference"]
        for split,bank in (("dev",course.assess_rows("dev")),("stage",course.bank("stage"))):
            summary=read(folder/"summary.json")
            path=folder/split/"rides.json"
            rows=read(path)
            failed=next(r for r in rows if not r["success"] and (split=="dev" or r["stage"]==6))
            failed.update(status="SUCCESS",success=1,qualified=True)
            summary[split]+=1
            if split=="stage":
                summary["skills"][5]+=1
            with self.subTest(split=split),patch.object(verify_series,"read",side_effect=lambda p:rows if p==path else read(p)):
                with self.assertRaisesRegex(ValueError,failed["name"]):
                    verify_series.evaluate(folder,summary,{split:{r["name"] for r in bank}})

    @unittest.skipUnless((HERE/"shortcourse49/orders.json").exists(),"Нужны учебные карты фазы 222")
    def test_shared_bank_for_all_registered_short_courses(self):
        reg=read(HERE/"shortcourse49/registration.json")
        cfg=dict(supplements=reg["banks"],family_bank=reg["train"])
        rows=verify_series.training_rows(cfg)
        for orders in read(HERE/"shortcourse49/orders.json").values():
            for sequence in orders.values():
                self.assertEqual(len(sequence),128)
                self.assertTrue(all(task in rows for task,_ in sequence))
        with self.assertRaises(ValueError):
            verify_series.training_rows(dict(cfg,supplements={}))


class OptimizerChecks(unittest.TestCase):
    def test_adam_performs_both_epochs_for_16_starts(self):
        net=torch.nn.Linear(1,8)
        torch.nn.init.zeros_(net.weight)
        torch.nn.init.zeros_(net.bias)
        learner=SimpleNamespace(net=net,optim=torch.optim.Adam(net.parameters()),updates=0,
                                cfg={"batch":20},rng=random.Random(123))
        paths=[[(1.,i%4,-2.1)] for i in range(16*4)]
        before=net.weight.detach().clone()
        with patch.object(objectives,"tensors",lambda states:[torch.tensor(states).view(-1,1)]):
            stats=pooled.fit_groups(learner,paths,[1.,-1.,1.,-1.]*16,"grpo",4)
        self.assertEqual((learner.updates,len(stats)),(32,32))
        self.assertFalse(torch.equal(net.weight,before))

    def test_threshold_projection_stays_enabled(self):
        net=torch.nn.Module()
        net.head=torch.nn.Sequential(torch.nn.Linear(623,128,bias=False))
        opt=projected.ThresholdAdam(net,torch.ones(128,8,1),.003)
        opt.w.grad=torch.ones_like(opt.w)
        learner=SimpleNamespace(net=net,optim=opt,updates=0)
        pooled.apply_update(learner)
        self.assertEqual(learner.updates,1)
        self.assertNotEqual(opt.gain.item(),0.)


class Publication(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)

    def test_fault_after_summary_restores_one_event(self):
        cfg=dict(seed=1,group=4,budget=16,origin="demo",method="grpo")
        folder=self.root/"runs"/night.key(cfg)/"16"
        summary=dict(commands=16,groups=1,updates=2,config=cfg)
        save(folder/"config.json",dict(config=cfg))
        save(folder/"summary.json",summary)
        with patch.object(measure,"HERE",self.root),patch.object(night,"HERE",self.root), \
                patch.object(night,"checked_score"),patch.object(family_report,"audit"), \
                patch.object(night,"initialize",side_effect=AssertionError):
            for _ in range(2):
                self.assertEqual(night.run_locked(cfg,None,None,None),summary)
            rows=course.lines(self.root/"events.jsonl")
            self.assertEqual([r["event"] for r in rows],["measured"])
            save(folder/"summary.json",dict(summary,updates=3))
            with self.assertRaisesRegex(ValueError,"conflicting"):
                night.run_locked(cfg,None,None,None)

    def test_no_new_training_after_publication_or_replay_failure(self):
        for fail,receipt in (("publish","end.json"),("replay","verified-target.json")):
            root=self.root/fail
            save(root/"phase-roster.json",[["Test","end.json","phase.py"]])
            (root/"phase.py").write_bytes(b"")
            calls=[]
            def child(args,**kwargs):
                script=Path(args[-1]).name
                calls.append(script)
                if script=="phase.py":
                    self.assertEqual(kwargs["env"]["E0103_PHASE_REPORT"],"defer")
                    save(root/receipt,dict(dev=50,n=100))
                elif fail=="replay" and calls.count(script)==1:
                    raise PermissionError
            with patch.object(dispatcher,"ROOT",root),patch.object(dispatcher.subprocess,"run",side_effect=child), \
                    patch.object(dispatcher,"checked_target",side_effect=digest), \
                    patch.object(family_report,"publish",side_effect=[PermissionError if fail=="publish" else None,None]):
                with self.assertRaises(PermissionError):
                    dispatcher._run_registered_phases()
                self.assertEqual(len(dispatcher.pending()),1)
                dispatcher._run_registered_phases()
                dispatcher._run_registered_phases()
                self.assertEqual(dispatcher.pending(),[])
                self.assertEqual(calls.count("phase.py"),1)
                self.assertEqual(calls[-1],"replay_leader.py")
                transitions=course.lines(root/"queue-upgrade/transitions.jsonl")
                self.assertEqual([t["event"] for t in transitions],["begin","end"])

    def test_checkpoint_rewrites_stale_or_absent_progress_at_budget(self):
        for start in (None,8):
            cfg=dict(method="grpo",seed=1,group=4,origin="demo",budget=16)
            parent=self.root/night.key(cfg)
            track=parent/"progress.json"
            if start:
                save(track,dict(commands=start,groups=1,updates=2,budget=16,peak_bytes=32))
            learner=SimpleNamespace(net=torch.nn.Linear(1,1),commands=16,updates=4)
            with patch.object(torch.cuda,"max_memory_allocated",return_value=24):
                night.save_progress(parent,learner,2,1.5,cfg,saved={"peak_bytes":64})
            result=read(track)
            self.assertEqual([result[k] for k in ("commands","groups","updates","peak_bytes")],[16,2,4,64])

    def test_partial_or_unterminated_last_event_and_malformed_interior(self):
        path=self.root/"events.jsonl"
        folder=self.root/"runs/demo/16"
        summary=dict(commands=16)
        good=json.dumps(dict(summary,folder="runs/demo/16",event="measured")).encode()
        part=good[:-2]
        with patch.object(night,"HERE",self.root):
            for tail in (good,part,b'{"event": "\xd0'):
                path.write_bytes(tail)
                night.recover_measurement(folder,summary)
                night.recover_measurement(folder,summary)
                self.assertTrue(path.read_bytes().endswith(b"\n"))
                self.assertEqual(len(course.lines(path)),1)
            copies=[p.read_bytes() for p in self.root.glob("events.jsonl.partial-*")]
            self.assertCountEqual(copies,[part,b'{"event": "\xd0'])
            original=part+b"\n"+good+b"\n"
            path.write_bytes(original)
            with self.assertRaises(ValueError):
                night.recover_measurement(folder,summary)
            self.assertEqual(path.read_bytes(),original)

    def test_target_must_be_backed_by_the_frozen_measurement(self):
        from protocol import DEV
        real=HERE/"verified-target.json"
        self.assertEqual(dispatcher.checked_target(real),digest(real))
        target=self.root/"verified-target.json"
        proof=read(real)
        for key,bad in (("dev",51),("weights","foreign"),("commands",1),("tape","wrong"),
                        ("bank","wrong"),("cfg",dict(proof["cfg"],origin="missing"))):
            save(target,dict(proof,**{key:bad}))
            with self.subTest(key=key),self.assertRaises(ValueError):
                dispatcher.checked_target(target)
        save(self.root/"phase-roster.json",[["T","ok.json","t.py"]])
        script=self.root/"t.py"
        script.write_text("pass")
        save(self.root/"runs/demo/1/summary.json",dict(dev=49))
        save(target,dict(dev=50,n=100,bank=digest(DEV),weights="wrong",cfg=proof["cfg"]))
        ledger=self.root/"queue-upgrade/transitions.jsonl"
        ledger.parent.mkdir()
        course.append(ledger,dict(title="T",marker="ok.json",script="t.py",event="begin",code=digest(script)))
        with patch.object(dispatcher,"ROOT",self.root),patch.object(dispatcher.subprocess,"run") as run:
            for action in (dispatcher.status,dispatcher._run_registered_phases):
                with self.assertRaises(ValueError):
                    action()
            run.assert_not_called()
            self.assertEqual(len(course.lines(ledger)),1)

    def test_registered_queue_cannot_be_truncated_or_reordered(self):
        roster=read(HERE/"phase-roster.json")
        registration=read(HERE/"review-20261216/queue-bindings.json")["roster"]
        dispatcher.checked_roster(roster,registration)
        split=registration["completed"]
        for bad in (roster[:split],roster[:split]+roster[split:split+2][::-1]+roster[split+2:]):
            with self.assertRaisesRegex(ValueError,"roster"):
                dispatcher.pending(bad)

    def test_authorized_queue_append_remains_possible(self):
        from hashlib import sha256
        def signature(rows):
            return sha256((json.dumps(rows,ensure_ascii=False,indent=2)+"\n").encode()).hexdigest()
        rows=[["One","a/complete.json","a.py"],["Two","b/complete.json","b.py"]]
        prior=dict(count=1,completed=1,sha256=signature(rows[:1]))
        save(self.root/"phase-code-revision.json",dict(code={},registrations={}))
        folder=self.root/"b"
        folder.mkdir()
        path=self.root/"b.py"
        path.write_bytes(b"# new phase")
        save(folder/"registration.json",dict(driver=digest(path)))
        registration=digest(folder/"registration.json")
        save(folder/"check.json",dict(registration=registration))
        with patch.object(dispatcher,"ROOT",self.root):
            with self.assertRaisesRegex(ValueError,"Unregistered"):
                dispatcher.checked_roster(rows,prior)
            backup=folder/"roster-before.json"
            backup.write_bytes((json.dumps(rows[:1],indent=2)+"\n").encode())
            save(folder/"admission.json",dict(index=2,entry=rows[-1],after="a.py",previous=prior["sha256"],
                 roster=signature(rows),registration=registration,check=digest(folder/"check.json")))
            dispatcher.checked_roster(rows,prior)
            with self.assertRaisesRegex(ValueError,"omits"):
                dispatcher.checked_roster(rows[:1],prior)
            original=backup.read_bytes()
            backup.write_bytes(b"[]")
            with self.assertRaisesRegex(ValueError,"admission"):
                dispatcher.checked_roster(rows,prior)
            backup.write_bytes(original)
            path.write_bytes(b"# replaced")
            with self.assertRaisesRegex(ValueError,"admission"):
                dispatcher.checked_roster(rows,prior)

    def test_goal_cannot_move_to_a_later_phase(self):
        folder=self.root/"runs/real/1024"
        point=dict(dev=50,stage=52,weights="same")
        proof=dict(cfg={"budget":1024})
        log=self.root/"events.jsonl"
        course.append(log,dict(point,time="2026-12-15T05:09:22+00:00",event="measured",folder="runs/real/1024"))
        start=dict(time="2026-12-15T05:10:00+00:00",marker="next",event="begin")
        with patch.object(dispatcher,"ROOT",self.root),patch.object(dispatcher,"dispatch_history",return_value=([start],{})):
            stamp=dispatcher.measurement_time(folder,point,proof)
            with self.assertRaisesRegex(ValueError,"outside"):
                dispatcher.check_phase_time(stamp,"goal")
            start["time"]="2026-12-15T04:49:09+00:00"
            dispatcher.check_phase_time(stamp,"goal")
            with self.assertRaisesRegex(ValueError,"frozen"):
                dispatcher.measurement_time(folder,dict(point,stage=53),proof)

    def test_invalid_training_prefix_blocks_resume_and_event_recovery(self):
        from resume_guard import resume_state
        ref=HERE/read(HERE/"pause-20261212-1410/receipt.json")["reference"]
        s=read(ref/"summary.json")
        cfg=s["config"]
        folder=self.root/"runs"/night.key(cfg)/str(cfg["budget"])
        save(folder/"config.json",dict(config=cfg))
        group=course.lines(ref.parent/"groups.jsonl")[0]
        tape=folder.parent/"groups.jsonl"
        record=group["rides"][0]
        record["commands"]="9"+record["commands"][1:]
        course.append(tape,group)
        state=dict(branch=folder.parent.name,net={},adam={},rng=(),cpu=[],cuda=[],schedule={},history={},elapsed=0.,
                   groups=1,commands=group["commands"],updates=group["updates"],tape=tape.stat().st_size)
        torch.save(state,folder.parent/"state.pt")
        with self.assertRaises(ValueError):
            resume_state(folder.parent,cfg)
        with patch.object(night,"checked_score"),patch.object(night,"recover_measurement") as event:
            with self.assertRaises(ValueError):
                night.checked_snapshot(folder,s,cfg)
            event.assert_not_called()

    def test_short_banks_and_timing_inputs_load_on_cpu(self):
        from service_short_choices import checked
        from service_shorttiming49 import masks_for
        self.assertEqual(len(checked("long")["action"]),6293)
        short=checked("short")
        self.assertEqual(len(short["action"]),10761)
        self.assertEqual(int(masks_for(short)["paired"].sum()),62)

    def test_return_checkpoint_bound_to_arm_and_registration(self):
        import return_pretraining as returns
        branch=returns.OUT/"models/original"
        cfg=read(branch/"8192/config.json")
        prior=returns.checked_state(branch/"state.pt",cfg)
        identity={k:cfg[k] for k in ("arm","registration","init")}
        latest=self.root/"state.pt"
        torch.save(dict(prior,identity=identity),latest)
        self.assertEqual(returns.checked_state(latest,cfg)["step"],8192)
        for field,value in (("arm","achieved"),("registration","different"),("init","changed"),("budget",512)):
            for state in (latest,branch/"state.pt"):
                with self.subTest(field=field,legacy=state!=latest),self.assertRaises(ValueError):
                    returns.checked_state(state,dict(cfg,**{field:value}))

    def test_auxiliary_service_counts_require_physical_replay(self):
        import service_short_reference as service
        rows=service.pack(service.decks("train")["long"])
        folder=service.OUT/"winner/train/long"
        tapes=[r for i in range(0,len(rows),20) for r in read(folder/f"{i:04d}.json")["rides"]]
        self.assertEqual(service.counts(rows,tapes),read(folder/"result.json")["counts"])
        for bad in (dict(commands="9"+tapes[0]["commands"][1:]),dict(status="SUCCESS",success=1,steps=1,commands="1",services="")):
            with self.assertRaises(ValueError):
                service.counts(rows,[dict(tapes[0],**bad),*tapes[1:]])

    def test_archived_sources_only_allow_registered_substitutions(self):
        import leader_transfer,rollout_improvement,conservative_returns
        for fn in (leader_transfer.nominate,rollout_improvement.register,conservative_returns.registration):
            with self.subTest(fn=fn.__module__):
                fn()
        receipt=HERE/"return-pretraining/check.json"
        current=dict(read(receipt),driver=digest(HERE/"return_pretraining.py"))
        course.register(receipt,current)
        with self.assertRaisesRegex(ValueError,"registration"):
            course.register(receipt,dict(current,commands=0))

    def test_pending_counter_excludes_negative_cpu_replay(self):
        import service_replay_pending as pending
        save(self.root/"summary.json",dict(dev=49))
        save(self.root/pending.RECEIPT,dict(n=0,all_records_equal=False))
        with self.assertRaisesRegex(ValueError,"native CPU"):
            pending.confirmed(self.root)
        second=read(HERE/"dev-top5-20261215/selection.json")["checkpoints"][1]
        self.assertTrue(pending.confirmed(HERE/second["point"]))

    def test_all_dispatch_receipts_must_match(self):
        rows=[]
        phases=[[p,p+".json",p+".py"] for p in ("A","B","C")]
        roster=self.root/"phase-roster.json"
        save(roster,phases)
        ledger=self.root/"queue-upgrade/transitions.jsonl"
        ledger.parent.mkdir()
        for title,marker,script in phases[:2]:
            (self.root/script).write_bytes(title.encode())
            save(self.root/marker,dict(phase=title))
            entry=dict(title=title,marker=marker,script=script,code=digest(self.root/script),
                       roster=digest(roster),time="2026-12-15T04:00:00+00:00")
            rows.extend((dict(entry,event="begin"),dict(entry,event="end",receipt=digest(self.root/marker))))
        def write(items):
            ledger.write_text("".join(json.dumps(i)+"\n" for i in items),encoding="utf-8")
        with patch.object(dispatcher,"ROOT",self.root),patch.object(dispatcher.subprocess,"run") as run:
            for bad in (rows[1:],rows[:-1]+[dict(rows[-1],code="wrong")],
                        rows+[dict(rows[0],marker="missing")],
                        rows[:-1]+[dict(rows[-1],time="2026-12-15T03:59:59+00:00")],
                        [dict(rows[0],time=None),*rows[1:]],
                        [dict(rows[0],time="2026-12-15T04:00:00"),*rows[1:]]):
                write(bad)
                with self.assertRaises(ValueError):
                    dispatcher._run_registered_phases()
            write(rows)
            self.assertEqual(dispatcher.pending(),[tuple(phases[-1])])
            save(self.root/"A.json",dict(phase="B"))
            for missing in (False,True):
                if missing:
                    (self.root/"A.json").unlink()
                with self.assertRaisesRegex(ValueError,"dispatch receipt"):
                    dispatcher._run_registered_phases()
            run.assert_not_called()

    def test_unfinished_end_is_repaired_without_training(self):
        import journal_io
        from hashlib import sha256
        save(self.root/"phase-roster.json",[["Test","end.json","phase.py"]])
        (self.root/"phase.py").write_bytes(b"")
        save(self.root/"end.json",{"ok":True})
        log=self.root/"queue-upgrade/transitions.jsonl"
        log.parent.mkdir()
        start=dict(title="Test",marker="end.json",script="phase.py",event="begin",code=sha256(b"").hexdigest(),
                   time="2026-12-15T04:00:00+00:00")
        log.write_bytes(json.dumps(start).encode()+b'\n{"event":"en')
        with patch.object(dispatcher,"ROOT",self.root),patch.object(dispatcher.subprocess,"run") as call, \
                patch.object(family_report,"publish") as publish:
            self.assertEqual(dispatcher.last_transition(),start)
            self.assertFalse(list(log.parent.glob("*.partial-*")))
            dispatcher._run_registered_phases()
            dispatcher._run_registered_phases()
            self.assertEqual([r["event"] for r in journal_io.rows(log)],["begin","end"])
            self.assertEqual(next(log.parent.glob("*.partial-*")).read_bytes(),b'{"event":"en')
            publish.assert_called_once()
            call.assert_called_once()
            self.assertEqual(Path(call.call_args.args[0][-1]).name,"replay_leader.py")

    def test_cached_preparation_restores_both_event_kinds_and_rechecks_leader(self):
        import service_head_training as head
        import service_shortturn49 as turns
        import service_startproof49 as starts
        from protocol import digest
        for method,n in ((turns,0),(starts,1)):
            out=self.root/method.__name__
            folder=out/"example"/str(n)
            save(out/"registration.json",{})
            cfg=dict(arm="example",budget=n,registration=digest(out/"registration.json"))
            save(folder/"config.json",cfg)
            summary=dict(config=cfg,step=n,weights="example",dev=45,stage=41,probe=dict(native=dict(wins=8)))
            save(folder/"summary.json",summary)
            with patch.object(method,"OUT",out),patch.object(measure,"HERE",self.root), \
                    patch("frontier.checked_probes",return_value=summary["probe"]), \
                    patch.object(night,"checked_score") as checks,patch.object(head,"replay") as verify:
                for _ in range(2):
                    self.assertEqual(method.point(None,"example",n),summary)
                self.assertEqual(checks.call_count,2)
                self.assertEqual(verify.call_count,2)
                save(folder/"summary.json",dict(summary,dev=46))
                with self.assertRaisesRegex(ValueError,"conflicting"):
                    method.point(None,"example",n)
        events=course.lines(self.root/"events.jsonl")
        self.assertEqual([v["event"] for v in events],["weight-head-measured","elite-donor-measured"])
        self.assertEqual([v["updates"] for v in events],[0,1])

    def test_existing_audit_does_not_authorize_a_changed_summary(self):
        folder=self.root/"runs/demo/16"
        summary=dict(config={},dev=9,commands=16)
        save(folder/"tape-audit.json",{})
        save(folder/"summary.json",dict(summary,dev=99,commands=777))
        course.append(self.root/"events.jsonl",dict(summary,event="measured",folder="runs/demo/16"))
        with patch.multiple(family_report,HERE=self.root,CARD=self.root), \
                self.assertRaisesRegex(ValueError,"measured event"):
            family_report.publish()
        self.assertFalse((self.root/"E-0103-blocks.md").exists())

    def test_native_replay_rejects_bad_identity_or_negative_verdict(self):
        import replay_leader as native
        folder=HERE/"axisstart49/east128/0"
        point=read(folder/"summary.json")
        receipt=read(folder/"dev-native-cpu-replay.json")
        self.assertEqual(native.checked_receipt(folder,point,receipt)["dev"],50)
        for field,value in (("all_records_equal",False),("verifier","other"),("budget",128),
                            ("n",50),("commands",1),("branch","other")):
            with self.subTest(field=field),self.assertRaises(ValueError):
                native.checked_receipt(folder,point,dict(receipt,**{field:value}))

    def test_probe_scores_are_derived_from_the_rides(self):
        from frontier import checked_probes
        folder=HERE/"axisstart49/east128/0"
        original=read(folder/"summary.json")
        scores=checked_probes(folder,folder/"weights.pt")
        self.assertEqual(scores,original["probe"])
        for band in ("d16","d32","native"):
            changed=dict(scores,**{band:dict(scores[band],wins=0)})
            with patch.object(measure,"read",side_effect=[dict(original,probe=changed),original["config"]]), \
                    patch.object(measure.journal_io,"record") as journal,self.assertRaisesRegex(ValueError,"probe tapes"):
                measure.prepared(folder,original["config"],Mock(),44)
            journal.assert_not_called()

    def test_each_interrupted_preparation_logs_once(self):
        import return_pretraining as ret
        import rollout_improvement as rollout
        import conservative_returns as conservative
        from shutil import copyfile
        for module,fn,arm,budget,label in ((ret,ret.train,"original",512,"return"),
                (rollout,rollout.prepare,"relative-clip",32,"rollout"),
                (conservative,conservative.train,"beta020",512,"conservative")):
            out=self.root/module.OUT.name
            folder=out/"models"/arm/str(budget)
            folder.mkdir(parents=True)
            for file in ("registration.json","training-registration.json","data.json"):
                if (module.OUT/file).is_file():
                    copyfile(module.OUT/file,out/file)
            for file in ("config.json","summary.json"):
                copyfile(module.OUT/"models"/arm/str(budget)/file,folder/file)
            summary=read(folder/"summary.json")
            save(folder/"summary.json",dict(summary,dev=50))
            with patch.object(module,"OUT",out),patch.object(measure,"HERE",self.root), \
                    patch.object(night,"checked_score"),patch("frontier.checked_probes",return_value=summary["probe"]), \
                    patch.object(module,"replay") as replay:
                for _ in range(2):
                    fn(arm,budget,None,None,None)
                self.assertEqual(replay.call_count,2)
        events=course.lines(self.root/"events.jsonl")
        self.assertEqual([r["event"] for r in events],[s+"-donor-measured" for s in ("return","rollout","conservative")])
        self.assertEqual([r["updates"] for r in events],[512,32,512])

    def test_substituted_nominee_cannot_enter_online_training(self):
        from protocol import digest
        import service_skillshift48 as core
        out=self.root/"shortturn49"
        save(out/"registration.json",{})
        save(out/"check.json",dict(registration=digest(out/"registration.json")))
        save(out/"admission.json",dict(check=digest(out/"check.json")))
        save(self.root/"previous/complete.json",{})
        tag="shortturn49-direct-0"
        fake={tag:dict(arm="localservicelong",step=4,weights="other")}
        save(out/"nominations.json",dict(points=list(fake.values()),nominees=fake))

        def rebuild():
            real={tag:dict(arm="direct",step=0,weights="original")}
            course.register(out/"nominations.json",dict(points=list(real.values()),nominees=real))

        with patch.multiple(core,OUT=out,HERE=self.root,PREVIOUS="previous",register=Mock(),nominate=rebuild,
                ONLINE=[1024],TARGET=self.root/"target",online=Mock(side_effect=AssertionError)), \
                patch.object(torch.cuda,"is_available",return_value=True),self.assertRaisesRegex(ValueError,"registration"):
            core.main()
        self.assertFalse((out/"complete.json").exists())

    def test_frozen_inventory_and_internal_corruption(self):
        import resume_audit_20261213 as archive
        import service_replay_pending as pending
        roster,report,inventory=archive.session79()
        self.assertEqual((len(roster),report["counts"]["snapshots"]),(79,318))
        self.assertEqual(inventory["inventory"]["E-0103"]["online"],1001)
        self.assertFalse(inventory["target"])
        f=self.root/"journal.jsonl"
        f.write_bytes(b'{"time":"2031"}\n{"broken":\n{"time":"2031"}\n')
        for reader in (archive.events,pending.lines):
            with self.assertRaises(json.JSONDecodeError):
                list(reader(f))

    def test_extension_excludes_later_transfer_snapshots(self):
        keys=verify_series.frozen_scope("extension")
        self.assertEqual(len(keys),81)
        self.assertFalse(any("leader-transfer" in key for key in keys))
        self.assertFalse(keys & verify_series.frozen_scope("distance"))
