import subprocess
import sys
import unittest
from types import SimpleNamespace

from analysis import stage1_full_policy_processor_connection as entry


class ProcessorConnectionGuardsTests(unittest.TestCase):
    def test_default_off_has_no_heavy_import_or_files(self):
        code = (
            "import sys; from analysis.stage1_full_policy_processor_connection import main; "
            "assert main([]) == 0; "
            "assert not {'torch', 'transformers', 'tokenizers', 'numpy', 'timm'} & set(sys.modules)"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_opt_in_requires_explicit_inputs(self):
        with self.assertRaisesRegex(ValueError, "Explicit independent"):
            entry.main(["--execute"])

    def test_missing_none_field_and_typed_mismatch_refused(self):
        with self.assertRaisesRegex(ValueError, "field missing"):
            entry.check_fields(SimpleNamespace(), {"fill": None})
        with self.assertRaisesRegex(ValueError, "values differ"):
            entry.check_fields(SimpleNamespace(flag=1), {"flag": True})
        with self.assertRaisesRegex(ValueError, "values differ"):
            entry.check_fields(SimpleNamespace(shape=(224, 224)), {"shape": [224, 224]})
        entry.check_fields(SimpleNamespace(flag=True, fill=None), {"flag": True, "fill": None})


if __name__ == "__main__":
    unittest.main()
