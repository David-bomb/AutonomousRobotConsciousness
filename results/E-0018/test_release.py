"""Пересчёт сохранённых dev, без вызова политики или итогового оценщика."""
import json
import unittest

import release


class DevSelection(unittest.TestCase):
    def test_reconstruct_both_frozen_epochs(self):
        result=release.verified_seal(release.HERE/"sealed.json")
        self.assertEqual(result["dev"],{"linear":65,"neural":55})
        self.assertEqual(result["selected"],"linear")

    def test_aggregate_cannot_overrule_outcomes(self):
        base=json.loads((release.HERE/"fit/frozen.json").read_bytes())
        actor=json.loads((release.HERE/"actor/summary.json").read_bytes())
        actor["dev"]["rl6"]["success"]=66
        with self.assertRaisesRegex(ValueError,"Neural dev score"):
            release.recount(base,actor)
        base["dev"]["success"]=54
        with self.assertRaisesRegex(ValueError,"linear checkpoint"):
            release.recount(base,actor)
