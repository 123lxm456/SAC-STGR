"""Worker output is visible live and retained even on nonzero exit."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from run_candidate import run_logged


class ConsoleTests(unittest.TestCase):
    def test_line_is_flushed_before_worker_exits(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            log = Path(tmp) / 'train.log'
            release = Path(tmp) / 'release'
            test = self
            class Console(StringIO):
                def write(self, value):
                    if 'ready' in value:
                        test.assertIn('ready', log.read_text(encoding='utf-8'))
                        release.write_text('continue', encoding='utf-8')
                    return super().write(value)
            script = ("import pathlib,time,sys\npath=pathlib.Path({!r})\n"
                      "print('ready',flush=True)\ndeadline=time.monotonic()+5\n"
                      "while not path.exists() and time.monotonic()<deadline: time.sleep(.02)\n"
                      "sys.exit(0 if path.exists() else 3)\n").format(str(release))
            with redirect_stdout(Console()):
                code = run_logged([sys.executable, '-u', '-c', script], log)
            self.assertEqual(code, 0, 'Console did not receive the line until after worker timeout')

    def test_console_and_log_capture_stdout_stderr_and_exit_code(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            log = Path(tmp) / 'train.log'
            console = StringIO()
            with redirect_stdout(console):
                code = run_logged([sys.executable, '-u', '-c',
                    "import sys; print('step=100'); print('failure detail', file=sys.stderr); sys.exit(7)"], log)
            self.assertEqual(code, 7)
            self.assertEqual(console.getvalue(), log.read_text(encoding='utf-8'))
            self.assertIn('step=100', console.getvalue())
            self.assertIn('failure detail', console.getvalue())
