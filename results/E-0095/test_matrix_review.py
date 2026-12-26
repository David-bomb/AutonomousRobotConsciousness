"""Обе точки сборки отчёта останавливаются до чтения закрытой выборки."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import common
import close_report
import wait_report


class MatrixReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # common makes the earlier E-0094/series.py visible too.
        spec=spec_from_file_location("driver95",common.HERE/"series.py")
        cls.driver=module_from_spec(spec)
        spec.loader.exec_module(cls.driver)

    def test_report_and_waiter_reach_the_audit_without_rewriting_matrix(self):
        class AuditReached(BaseException):
            pass
        registered=common.read(common.HERE/"matrix.json")
        self.assertEqual(len(registered["configs"]),80)
        with tempfile.TemporaryDirectory() as tmp, patch.object(wait_report,"HERE",Path(tmp)), \
                patch.object(common,"save",side_effect=AssertionError("unexpected registration")), \
                patch.object(self.driver,"save",side_effect=AssertionError("unexpected registration")), \
                patch.object(close_report,"read",return_value={"reason":"exhausted"}), \
                patch.object(close_report,"audit",side_effect=AuditReached) as audit, \
                patch.object(close_report,"lines",side_effect=AssertionError("unexpected data access")):
            (Path(tmp)/"terminal.json").write_text("{}")
            self.assertEqual(self.driver.register_matrix(),registered)
            for entry in (close_report.finish,wait_report.main):
                with self.assertRaises(AuditReached):
                    entry()
            self.assertEqual(audit.call_count,2)
            self.assertFalse((Path(tmp)/"report-error.json").exists())

    def test_unapproved_sources_and_changed_settings_fail_before_audit(self):
        digest=common.digest
        read=common.read
        with patch.object(close_report,"read",return_value={"reason":"exhausted"}), \
                patch.object(close_report,"audit",side_effect=AssertionError("unverified matrix")) as audit:
            for name in ("series.py","runtime.py","common.py","block_restore.py","learning.py",
                         "matrix.json","qualification-revision.json","decision-recheck.json"):
                def altered(path):
                    return "bad" if path==common.HERE/name else digest(path)
                with patch.object(common,"digest",side_effect=altered):
                    for check in (self.driver.register_matrix,close_report.finish):
                        with self.subTest(file=name,call=check.__name__),self.assertRaises((ValueError,RuntimeError)):
                            check()
            def drift(path):
                value=read(path)
                if path==common.HERE/"matrix.json":
                    value["configs"][0]["lr"]=.1
                return value
            with patch.object(common,"read",side_effect=drift):
                for check in (self.driver.register_matrix,close_report.finish):
                    with self.assertRaises(RuntimeError):
                        check()
            audit.assert_not_called()
