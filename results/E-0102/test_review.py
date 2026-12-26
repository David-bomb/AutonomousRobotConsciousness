"""Проверки правил зачёта, награды и регистрации без обучения."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import paired_curriculum as inputs
import verify
import qualify
import runtime
from group_curriculum import EXPANSION, next_size
from series_driver import completed_decision


class ReviewTests(unittest.TestCase):
    def test_service_gate(self):
        for stage, group, required, visits, passed in [
                (4, 0, "F", "FR", True), (4, 1, "R", "RF", True),
                (5, 0, "FR", "RF", False), (5, 1, "RF", "RF", True),
                (4, 2, "", "R", False), (5, 3, "R", "RF", False),
                (5, 3, "R", "R", True), (4, 0, "F", "R", False)]:
            row = dict(stage=stage, group=group, required=required)
            with self.subTest(row=row, visits=visits):
                self.assertEqual(runtime.qualify(dict(status="SUCCESS", services=visits), row), passed)
                self.assertFalse(runtime.qualify(dict(status="EMPTY", services=visits), row))

    def test_real_training_tape_with_extra_visit(self):
        root = inputs.HERE
        train = {r["name"]:r for r in inputs.course.bank("train")}
        for path, number in [(inputs.OLD/"q-service-adaptive/b009/train.jsonl", 68),
                             (root/"scratch/b12/train.jsonl", 1041)]:
            tape = json.loads(path.read_bytes().splitlines()[number-1])
            ride = runtime.Ride(train[tape["name"]])
            for command in tape["commands"]:
                ride.step(int(command))
            self.assertEqual((ride.record()["status"], ride.record()["qualified"]), ("SUCCESS", True))

    def test_resume_recounts_threshold_and_checks_cohort(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root/"official/grpo"
            maps = [dict(name=f"validation-{i}", grid=["AB"], fuel=1, health=3, family="fixture")
                    for i in range(100)]
            names = qualify.candidate_names("grpo")
            weights = root/names[0]/"weights.pt"
            weights.parent.mkdir()
            weights.write_bytes(b"frozen")
            sha = qualify.digest(weights)
            qualify.save(weights.parent/"dev/result.json",dict(episodes=100,successes=42,bump_rate=.03))
            self.enterContext(patch.object(qualify, "dev_result",lambda p,w:qualify.read(p/"result.json")))
            for name in names:
                candidate = dict(eligible=True, weights=weights.relative_to(root).as_posix(),
                                 sha256=sha, score=42, collisions=.03)
                qualify.save(root/name/"result.json", candidate if name==names[0] else dict(eligible=False))
            with patch.object(qualify, "HERE", root):
                candidates, chosen = qualify.selection("grpo")
            qualify.save(dest/"nomination.json", dict(candidates=candidates, nominee=chosen,
                                                      validation=qualify.VALID_HASH))
            with patch.object(qualify, "assess_rows", return_value=maps), patch.object(qualify, "HERE", root), \
                    patch("series_driver.HERE", root):
                for score in (49, 50):
                    for i, row in enumerate(maps):
                        ride = qualify.CourseRide(qualify.enriched(row))
                        ride.step(1 if i < score else 0)
                        qualify.save(dest/"rides"/f"{i:03}.json", dict(ride.record(),
                            nomination_sha256=qualify.digest(dest/"nomination.json")))
                    decision = dict(total=100, weights=sha, threshold_reached=score >= 50)
                    qualify.save(dest/"decision.json", decision)
                    self.assertEqual(completed_decision("grpo"), decision)
                    qualify.save(dest/"decision.json", dict(decision, threshold_reached=not decision["threshold_reached"]))
                    with self.assertRaises(ValueError):
                        completed_decision("grpo")
                qualify.save(dest/"decision.json", decision)
                last = qualify.read(dest/"rides/099.json")
                for bad in (dict(last, name=maps[98]["name"]), dict(last, success=1, status="EMPTY")):
                    qualify.save(dest/"rides/099.json", bad)
                    with self.assertRaises(ValueError):
                        completed_decision("grpo")
                (dest/"rides/099.json").unlink()
                with self.assertRaises(ValueError):
                    completed_decision("grpo")

    def test_jointly_falsified_length_and_reward(self):
        row = next(r for r in inputs.course.bank("train") if r["name"] == "c95-train-s1-003")
        length = verify.feasible_length(tuple(row["grid"]), row["fuel"], row["health"])
        self.assertEqual(length, 3)
        ride = dict(shortest=3, status="SUCCESS", success=1, steps=7, actual_return=0.9840714292645147)
        verify.check_return(ride, length)
        for change in (dict(shortest=7, actual_return=1.), dict(actual_return=1.)):
            with self.assertRaises(ValueError):
                verify.check_return(dict(ride, **change), length)

    def test_expansion_at_either_threshold(self):
        def resulting(n, blocks):
            return next_size(100, [dict(before=8, after=16)]*n, blocks, EXPANSION)
        self.assertEqual([resulting(49, 2), resulting(50, 1), resulting(0, 3)], [100, 200, 200])
        folder = inputs.OLD/"grpo-adaptive-distance"
        decisions = inputs.read(folder/"b001/map-decisions.json")
        revision = inputs.read(folder/"expansion-clarification.json")
        self.assertEqual(revision["original_sha256"], inputs.digest(folder/"config.json"))
        self.assertEqual({key:revision[key] for key in EXPANSION}, EXPANSION)
        self.assertEqual(sum(r["after"] > r["before"] for r in decisions), 88)
        self.assertEqual(next_size(100, decisions, 1, revision), len(inputs.read(folder/"b002/plan.json")["current"]))

    def test_pins_observation_and_requires_every_source(self):
        expected = inputs.expected_registration()["sources"]
        self.assertEqual(inputs.source_hashes(), expected)
        self.assertIn("results/E-0018/policy.py", expected)
        with patch.object(inputs, "DEV", inputs.HERE/"missing-source"):
            with self.assertRaises(FileNotFoundError):
                inputs.source_hashes()


if __name__ == "__main__":
    unittest.main()
