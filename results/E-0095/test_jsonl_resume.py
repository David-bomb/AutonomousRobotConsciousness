import json
from pathlib import Path
import tempfile
import unittest

from common import append, lines, resume_lines


class ResumeTape(unittest.TestCase):
    def test_complete_last_record_or_incomplete_utf8(self):
        with tempfile.TemporaryDirectory() as temp:
            tape=Path(temp)/"rides.jsonl"
            for ending in (b"",b'\n{"a":"\xd1'):
                tape.write_bytes(b'{"n":1}'+ending)
                self.assertEqual(resume_lines(tape),[{"n":1}])
                append(tape,{"n":2})
                self.assertEqual(lines(tape),[{"n":1},{"n":2}])
            backup,=tape.parent.glob("*.partial-*")
            self.assertEqual(backup.read_bytes(),b'{"a":"\xd1')
            tape.write_bytes(b'{"n":1}')
            append(tape,{"n":2})
            self.assertEqual(lines(tape),[{"n":1},{"n":2}])

    def test_internal_corruption_is_fatal(self):
        with tempfile.TemporaryDirectory() as temp:
            tape=Path(temp)/"rides.jsonl"
            original=b'{"n":1}\n{"n":\n{"n":3}'
            tape.write_bytes(original)
            with self.assertRaises(json.JSONDecodeError):
                resume_lines(tape)
            self.assertEqual(tape.read_bytes(),original)
