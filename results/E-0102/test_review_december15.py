"""Синтетические решения E-0095 и ранее записанные упражнения E-0102."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import Mock, patch

from paired_curriculum import HERE, course
import series


class Recheck(unittest.TestCase):
    def test_driver_checks_existing_decision_in_both_directions(self):
        for score, flag in [(49, True), (50, False), (50, True)]:
            with self.subTest(score=score, flag=flag), tempfile.TemporaryDirectory() as name:
                root = Path(name)
                weights = root/"fixture.pt"
                weights.write_bytes(b"dummy")
                sha = series.digest(weights)
                result = dict(id="A", eligible=True, weights=weights.name, sha256=sha, score=3, collisions=0)
                matrix = root/"matrix.json"
                series.save(matrix, dict(configs=[dict(id="A", block="baseline")]))
                folder = root/"official"/sha
                series.save(folder/"nomination.json",dict(candidate=result, block="baseline", eligible=[result],
                    inference=series.digest(series.LEGACY/"policy_impl.py"), validation=series.VALID_HASH,
                    matrix=series.digest(matrix)))
                names = [str(i) for i in range(100)]
                series.save(folder/"registered.json",dict(id="A-V100",purpose="Зачёт E-0020",maps=names,weights=sha))
                stream = folder/"rides.jsonl"
                for i, key in enumerate(names):
                    series.append(stream,dict(name=key,success=int(i<score),status="SUCCESS" if i<score else "EMPTY"))
                series.save(folder/"result.json",dict(episodes=100,successes=score,
                            hash_rides=series.digest(stream),hash_weights=sha))
                series.save(folder/"decision.json",dict(threshold_reached=flag,total=100,weights=sha))
                with patch.multiple(series, HERE=root, register_matrix=Mock(), run_config=Mock(return_value=result),
                                    assess_rows=Mock(side_effect=AssertionError),event=Mock(side_effect=AssertionError)):
                    if flag == (score >= 50):
                        series.main()
                        self.assertEqual(series.read(root/"terminal.json")["reason"], "threshold")
                    else:
                        with self.assertRaisesRegex(ValueError,"threshold decision"):
                            series.main()
                        self.assertFalse((root/"terminal.json").exists())
                    (folder/"result.json").unlink()
                    with self.assertRaisesRegex(ValueError, "without the original result"):
                        series.main()

    def test_archived_short_start_is_navigation_only(self):
        folder = HERE/"scratch/b04"
        saved = json.loads((folder/"train.jsonl").read_bytes().splitlines()[1412])
        row = next(r for r in course.read(folder/"short-maps.json") if r["name"] == saved["name"])
        self.assertEqual((saved["name"],row["required"],saved["qualified"]),("c95-train-s5-160-short16","R",False))
        ride = course.CourseRide(row)
        for cmd in saved["commands"]:
            ride.step(int(cmd))
        current = ride.record()
        self.assertTrue(current["qualified"])
        self.assertEqual(current["exercise"], "short_navigation")
        self.assertIsNone(current["stage"])
        self.assertEqual((current["steps"],current["shortest"],current["actual_return"],current["services"]),
                         (14,14,1.0,""))
        self.assertEqual(row["stage"],5)
        self.assertEqual(course.training_summary([current])["short_navigation"],
                         dict(episodes=1,finishes=1,shortest_finishes=1))
        self.assertEqual(course.training_summary([saved])["qualified"],1)
        self.assertFalse(saved["qualified"])

    def test_generated_short_drops_junction_but_keeps_local_service_tasks_intact(self):
        row = dict(name="fixture-train",family="f",stage=2,group=1,junction=[1,0],arm_delta=[1,0],
                   grid=["A.......B"],fuel=1,health=1)
        task = course.short_map(row, 1, 4)
        self.assertTrue(set(task).isdisjoint({"stage","group","junction","arm_delta"}))
        self.assertFalse(course.CourseRide(task).record()["qualified"])
        local = dict(row, name="fixture-train-local-F",parent=row["name"],target_service="F")
        self.assertIs(course.navigation_task(local),local)
        self.assertIs(course.navigation_task(row),row)
