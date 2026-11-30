"""Missing configuration must stop before imports or run-directory creation."""
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_candidate


class ProtocolTests(unittest.TestCase):
    def test_missing_protocol_fails_before_creating_output(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            temporary = Path(tmp)
            (temporary / 'plan').mkdir()
            (temporary / 'plan' / 'p5').mkdir()
            errors = StringIO()
            with patch.object(run_candidate, 'ROOT', temporary), \
                    patch.object(sys, 'argv', ['run_candidate.py', '--seed', '41', '--prepare-only',
                                              '--output-root', str(temporary / 'runs')]), \
                    redirect_stderr(errors):
                with self.assertRaises(SystemExit) as caught:
                    run_candidate.main()
            self.assertEqual(caught.exception.code, 2)
            self.assertIn('Missing required protocol', errors.getvalue())
            self.assertFalse((temporary / 'runs').exists())

    def test_current_protocol_loads_and_bad_json_or_budget_is_rejected(self):
        protocol = run_candidate.load_protocol(ROOT / 'plan/p5/protocol.json', 'm1')
        self.assertEqual(protocol['online']['decision_steps'], 100000)
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp) / 'protocol.json'
            path.write_text('{', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Cannot read protocol'):
                run_candidate.load_protocol(path, 'm1')
            protocol['online']['decision_steps'] = 10
            path.write_text(json.dumps(protocol), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '100,000'):
                run_candidate.load_protocol(path, 'm1')
