"""Local functional validation only, with existing optional test dependencies."""
import json,os,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
os.chdir(ROOT)
# Select only the existing pure-Python TensorBoard package, not an entire
# environment whose native extensions target a different Python ABI.
import importlib.util
_tb=Path('D:/Anaconda3/envs/anomaly/Lib/site-packages/tensorboard')
_spec=importlib.util.spec_from_file_location('tensorboard',_tb/'__init__.py',submodule_search_locations=[str(_tb)])
_tb_module=importlib.util.module_from_spec(_spec)
sys.modules['tensorboard']=_tb_module
_spec.loader.exec_module(_tb_module)
sys.path.append(str(ROOT/'tmp/validation-deps'))
suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
result=unittest.TextTestRunner(verbosity=2).run(suite)
summary=dict(tests_run=result.testsRun,passed=result.wasSuccessful(),failures=len(result.failures),
 errors=len(result.errors),skipped=len(result.skipped),skip_reasons=[str(reason) for _,reason in result.skipped],
 environment='Windows CPU; MKL_THREADING_LAYER=SEQUENTIAL; only compatible pure-Python TensorBoard selected; existing tmp/validation-deps appended',
 evidence='functional/synthetic only; no new SUMO training or evaluation')
Path(__file__).with_name('unit-results.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary))
sys.exit(0 if result.wasSuccessful() else 1)
