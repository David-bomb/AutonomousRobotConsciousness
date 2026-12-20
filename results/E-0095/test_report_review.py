"""Изолированное закрытие E-0095. Карты, решения и оба журнала искусственные."""
from copy import deepcopy
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import Mock, patch

import common
import close_report as report
import runtime
import wait_report
from common import digest, read, save


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(json.dumps(row).encode()+b"\n" for row in rows))


class CloseReport(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        here=self.here=root/"results/E-0095"
        here.mkdir(parents=True)
        self.journal=root/"journal.md"
        self.journal.write_text("## Поэтапное обучение RL\n\n## Запуски новой серии\n",encoding="utf-8")
        self.log=here/"events.jsonl"
        self.log.write_bytes(b"")
        self.marker=here/"completion-audit.json"
        self.out=here/"result.md"
        dev=root/"dev.jsonl"
        self.valid=root/"toy.jsonl"
        self.rows=[dict(name=f"demo-{i}",grid=["AB"],family="toy",fuel=1,health=3) for i in range(100)]
        write_rows(dev,self.rows)
        write_rows(self.valid,[dict(row,name="other-"+row["name"]) for row in self.rows])
        self.cfg=[dict(id="first",method="dqn",schedule="mixed",block="dqn"),
                  dict(id="second",method="sarsa",schedule="mixed",block="sarsa")]
        save(here/"matrix.json",dict(configs=self.cfg))
        save(here/"data/manifest.json",dict(inputs={dev.name:digest(dev)}))
        write_rows(here/"data/train.jsonl",[dict(name=str(i)) for i in range(900)])
        legacy=root/"results/E-0094"
        legacy.mkdir()
        (legacy/"policy_impl.py").write_text("inference")
        overrides=dict(HERE=here,ROOT=root,JOURNAL=self.journal,LEGACY=legacy,DEV=dev,
                       VALID=self.valid,VALID_HASH=digest(self.valid))
        for module in (report,common,runtime,wait_report):
            self.enterContext(patch.multiple(module,**{k:v for k,v in overrides.items() if hasattr(module,k)}))
        self.enterContext(patch.multiple(report,audit=Mock(),diagnose=Mock(),
                                      verified_matrix=Mock(return_value={"configs":self.cfg})))
        blocks=[]
        self.candidates=[]
        for i,cfg in enumerate(self.cfg):
            rid=cfg["id"]
            folder=here/"runs"/rid
            folder.mkdir(parents=True)
            (folder/"initial.pt").write_bytes(b"same")
            for n in (110,230,484,900):
                key=f"{rid}-S0-N{n}"
                blocks.append(dict(id=key,gates={}))
                final=folder/f"s0-n{n}"
                save(final/"registered.json",dict(id=key,config=cfg,matrix=digest(here/"matrix.json"),
                          bank=digest(here/"data/manifest.json"),stage=0))
                weights=final/"weights.pt"
                weights.write_text(key)
                save(final/"train-result.json",dict(commands=100,covered=[str(j) for j in range(n)],
                                                    weights=digest(weights)))
            stats=self.assessment(folder/"dev",rid+"-DEV","Отбор на dev-100",weights,dev,0)
            result=dict(id=rid,eligible=True,score=0,collisions=stats["bump_rate"],
                        weights=weights.relative_to(here).as_posix(),sha256=digest(weights))
            save(folder/"result.json",result)
            self.candidates.append(result)
            dest=here/"official"/result["sha256"]
            save(dest/"nomination.json",dict(candidate=result,block=cfg["block"],eligible=[result],
                 inference=digest(legacy/"policy_impl.py"),validation=digest(self.valid),matrix=digest(here/"matrix.json")))
            self.assessment(dest,rid+"-V100","Зачёт E-0020",weights,self.valid,50*i)
            save(dest/"decision.json",dict(threshold_reached=bool(i),total=100,weights=digest(weights)))
        save(here/"coverage-audit.json",dict(blocks=blocks,promotion_discrepancies=[]))
        save(here/"terminal.json",dict(reason="threshold",candidate=result,official=dest.relative_to(here).as_posix()))

    def assessment(self,dest,rid,purpose,weights,path,wins):
        rows=common.lines(path)
        save(dest/"registered.json",dict(id=rid,purpose=purpose,matrix=digest(self.here/"matrix.json"),
             bank=digest(self.here/"data/manifest.json"),weights=digest(weights),seed=common.SEED,device="cuda:0",
             maps=[r["name"] for r in rows],decision="Одна жадная поездка на каждой из 100 карт."))
        records=[]
        for i,row in enumerate(rows):
            ride=runtime.Ride(row)
            ride.step(1 if i<wins else 0)
            records.append(ride.record())
        stream=dest/"rides.jsonl"
        write_rows(stream,records)
        stats=runtime.summarize(records)
        stats.update(hash_weights=digest(weights),hash_rides=digest(stream))
        save(dest/"result.json",stats)
        return stats

    def assert_closed_once(self,score=50):
        self.assertEqual(read(self.marker)["report"],digest(self.out))
        best=read(self.marker)["best"]
        self.assertEqual((best["id"],best["sha256"],best["block"],best["score"]),
                         ("second",self.candidates[1]["sha256"],"sarsa",score))
        self.assertEqual([x["run"] for x in common.lines(self.log)],["C95-CLOSE"])
        self.assertEqual(self.journal.read_text(encoding="utf-8").count("| C95-CLOSE · "),1)
        self.assertEqual(report.verify_journal(),1)

    def test_both_paths_reject_swaps_and_tie_break_changes_before_validation(self):
        target=self.here/"runs/second/result.json"
        first,second=self.candidates
        for entry in (report.finish,wait_report.main):
            for forged in (first,dict(first,id="second"),dict(second,collisions=0.5),dict(second,score=1)):
                save(target,forged)
                with self.subTest(entry=entry.__module__,fields=forged), \
                     patch.object(report,"digest",side_effect=lambda p: self.fail("premature access") if p==self.valid else digest(p)):
                    with self.assertRaises(ValueError):
                        entry()
                    self.assertFalse(self.out.exists())
                    self.assertFalse(self.marker.exists())

    def test_nomination_must_match_the_entire_cohort_before_validation(self):
        path=self.here/"official"/self.candidates[1]["sha256"]/"nomination.json"
        original=read(path)
        for field,change in (("block","dqn"),("eligible",self.candidates),("matrix","other"),
                             ("candidate",dict(self.candidates[1],id="first"))):
            save(path,dict(original,**{field:change}))
            with self.subTest(field=field),patch.object(report,"digest",side_effect=lambda p:
                    self.fail("premature access") if p==self.valid else digest(p)):
                with self.assertRaises(ValueError):
                    report.finish()
                self.assertFalse(self.out.exists())

    def test_journal_replacement_interruption(self):
        replace=Path.replace
        def interrupted(src,dest):
            if dest==self.journal:
                raise OSError("write interrupted")
            return replace(src,dest)
        with patch.object(Path,"replace",interrupted),self.assertRaisesRegex(OSError,"write interrupted"):
            wait_report.main()
        self.assertEqual(len(common.lines(self.log)),1)
        self.assertNotIn("C95-CLOSE",self.journal.read_text(encoding="utf-8"))
        self.assertFalse(self.marker.exists())
        wait_report.main()
        self.assert_closed_once()
        report.finish()
        self.assert_closed_once()

    def test_missing_completion_does_not_duplicate_closure(self):
        report.finish()
        self.assert_closed_once()
        self.marker.unlink()
        wait_report.main()
        self.assert_closed_once()

    def test_legacy_completion_with_missing_markdown(self):
        report.finish()
        self.journal.write_text("## Поэтапное обучение RL\n\n## Запуски новой серии\n",encoding="utf-8")
        with patch.object(wait_report,"finish",side_effect=AssertionError("reopened assessment")):
            wait_report.main()
        self.assert_closed_once()

    def test_legacy_marker_precedes_event_or_preserves_partial_record(self):
        report.finish()
        for tail in (b"", b'{"run":"C95-CL'):
            with self.subTest(tail=tail):
                self.log.write_bytes(tail)
                self.journal.write_text("## Поэтапное обучение RL\n\n## Запуски новой серии\n",encoding="utf-8")
                wait_report.main()
                self.assert_closed_once()
        backup,=self.here.glob("events.jsonl.partial-*")
        self.assertEqual(backup.read_bytes(),tail)

    def test_conflicting_events_are_not_silently_replaced(self):
        report.finish()
        original,=common.lines(self.log)
        for entries in ([dict(original,summary="other")],[original,original]):
            with self.subTest(entries=entries):
                write_rows(self.log,entries)
                before=self.journal.read_bytes()
                with self.assertRaises(ValueError):
                    wait_report.main()
                self.assertEqual(before,self.journal.read_bytes())
                self.assertEqual(common.lines(self.log),entries)

    def test_corrupt_decision_or_records_prevent_closure(self):
        folder=self.here/"official"/self.candidates[1]["sha256"]
        original=read(folder/"decision.json")
        save(folder/"decision.json",dict(original,weights="other"))
        with self.assertRaises(ValueError):
            report.finish()
        save(folder/"decision.json",original)
        stream=folder/"rides.jsonl"
        rows=common.lines(stream)
        rows[0]["commands"]="0"
        write_rows(stream,rows)
        save(folder/"result.json",dict(read(folder/"result.json"),hash_rides=digest(stream)))
        with self.assertRaises(ValueError):
            report.finish()
        self.assertFalse(self.out.exists())
        self.assertFalse(self.marker.exists())
        self.assertEqual(common.lines(self.log),[])

    def test_old_marker_cannot_publish_a_forged_summary(self):
        candidate=self.candidates[1]
        folder=self.here/"official"/candidate["sha256"]
        self.assessment(folder,"second-V100","Зачёт E-0020",self.here/candidate["weights"],self.valid,3)
        save(folder/"decision.json",dict(threshold_reached=False,total=100,weights=candidate["sha256"]))
        save(self.here/"terminal.json",dict(reason="exhausted",configs=2))
        report.finish()
        saved=read(self.marker)
        self.log.write_bytes(b"")
        self.journal.write_text("## Поэтапное обучение RL\n\n## Запуски новой серии\n",encoding="utf-8")
        initial=self.journal.read_bytes()
        original_open=Path.open
        def guard(path,*args,**kwargs):
            if path==self.valid or path.is_relative_to(self.here/"official"):
                self.fail("completion repair reopened the sealed assessment")
            return original_open(path,*args,**kwargs)
        alterations=[
            (("best","score"),33), (("best","score"),3.0), (("best","id"),"first"), (("nominees",0,"score"),34),
            (("configs",0,"dev"),12), (("nominees",1,"block"),"dqn"), (("common_initial_sha256",),"abc"),
            (("reason",),"threshold"), (("nominees",),saved["nominees"][1:]), (("best","score"),43)]
        with patch.object(Path,"open",guard):
            for keys,value in alterations:
                forged=deepcopy(saved)
                node=forged
                for key in keys[:-1]:
                    node=node[key]
                node[keys[-1]]=value
                if value==43:
                    forged["nominees"][1]["score"]=43
                save(self.marker,forged)
                with self.subTest(field=keys,value=value):
                    with self.assertRaises(ValueError):
                        wait_report.main()
                    self.assertEqual(self.log.read_bytes(),b"")
                    self.assertEqual(self.journal.read_bytes(),initial)
            save(self.marker,saved)
            wait_report.main()
            self.assert_closed_once(3)

    def test_existing_completion_still_checks_public_results(self):
        report.finish()
        initial=self.journal.read_bytes(),self.log.read_bytes()
        save(self.here/"runs/second/result.json",self.candidates[0])
        with self.assertRaises(ValueError):
            wait_report.main()
        self.assertEqual(initial,(self.journal.read_bytes(),self.log.read_bytes()))
