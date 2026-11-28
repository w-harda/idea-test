"""启动器无GPU测试：暂停交接、子进程返回码及CPU护栏兼容。"""
from pathlib import Path
import importlib.util,subprocess,sys
import pytest
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('cosine_supervisor',ROOT/'operations/gh_temporal_cosine_aug5_supervisor.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def test_return_code_stops_real_failure():
    m.check_return('boundary',3,3)
    with pytest.raises(RuntimeError,match='stopped without retry'):m.check_return('smoke',1,0)

@pytest.mark.parametrize('state',['T','Z','S'])
def test_proc_state_parses_parentheses_and_no_missing_process(tmp_path,state):
    p=tmp_path/'12';p.mkdir();(p/'stat').write_text('12 (python worker) '+state+' 1 2 3')
    assert m.proc_state(12,tmp_path)==state
    assert m.proc_state(13,tmp_path) is None

def test_cpu_audit_import_order_keeps_neural_guard():
    code="""
import torch
def deny(*a,**k):raise AssertionError('CUDA forbidden')
torch.cuda._lazy_init=deny
import torchvision.transforms.functional
from tbps.alternating.parents import cpu_restore_only,no_optimizer_steps
with cpu_restore_only(()),no_optimizer_steps():
    try:torch.nn.Linear(2,2)(torch.ones(1,2))
    except Exception as e:
        assert 'forbidden' in str(e) or 'CPU' in str(e) or 'neural' in str(e),repr(e)
    else:raise AssertionError('neural guard unexpectedly disabled')
assert not torch.cuda.is_initialized()
"""
    result=subprocess.run([sys.executable,'-B','-c',code],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
