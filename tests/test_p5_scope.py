"""Retired compatibility must never disguise protocol or source changes."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_scope import projected, canonical_runtime
class ScopeTests(unittest.TestCase):
    def test_no_protocol_projection(self):
        protocol = {'version':'old', 'policy_variants':['m1']}
        self.assertIs(projected(protocol), protocol)
    def test_source_changes_remain_visible(self):
        path = 'src/sac_rwb/algos/p5_models.py'
        self.assertNotEqual(canonical_runtime(path,b'old'),canonical_runtime(path,b'new'))
