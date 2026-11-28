"""双摘要域、真实权重绑定与原错误复现；仅CPU。"""
from pathlib import Path
import copy,importlib.util,sys
import pytest,torch
OLD=Path('/home/lzf/ldx/projects/idea-test-tbps-gh-temporal-cosine-aug5-20261128')
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(OLD/'src'));sys.path.insert(0,str(ROOT/'operations'))
from cosine_recovery.bridge import pair,HashBridge
from cosine_recovery.audit_math_v2 import audit_attraction
from tbps.artifacts import ArtifactError

@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    torch.set_num_threads(2)
    def deny(*a,**k):raise AssertionError('CUDA forbidden')
    monkeypatch.setattr(torch.cuda,'_lazy_init',deny)
    yield
    assert not torch.cuda.is_initialized()

def fixture():
    initial=pair({'weight':torch.tensor([1.,2.])})
    middle=pair({'weight':torch.tensor([2.,3.])})
    final=pair({'weight':torch.tensor([3.,4.])})
    log={'round':1,'H_before':initial['tree_sha'],'H_after':final['tree_sha'],
        'H':[{'H_state_sha256_before':initial['legacy_sha'],'H_state_sha256_after':middle['legacy_sha']},
             {'H_state_sha256_before':middle['legacy_sha'],'H_state_sha256_after':final['legacy_sha']}]}
    return HashBridge(initial,final,{1:final},1),log,initial,final

def test_same_weights_two_distinct_hash_algorithms_full_chain():
    b,log,a,z=fixture();assert a['tree_sha']!=a['legacy_sha']
    assert b.endpoints(log)==(a['legacy_sha'],z['legacy_sha'])
    assert b.finish()['rounds']==[1]

@pytest.mark.parametrize('what',['first_step','middle_step','last_step','tree_before','tree_after','checkpoint','round_order'])
def test_corruption_rejected_without_skipping_continuity(what):
    b,log,a,z=fixture()
    if what=='first_step':log['H'][0]['H_state_sha256_before']='0'*64
    if what=='middle_step':log['H'][1]['H_state_sha256_before']='0'*64
    if what=='last_step':log['H'][-1]['H_state_sha256_after']='0'*64
    if what=='tree_before':log['H_before']='0'*64
    if what=='tree_after':log['H_after']='0'*64
    if what=='checkpoint':b.checkpoints[1]={'tree_sha':z['tree_sha'],'legacy_sha':'0'*64}
    if what=='round_order':log['round']=2
    with pytest.raises(ArtifactError):b.endpoints(log)

def test_cannot_finish_without_all_rounds():
    b,*_=fixture()
    with pytest.raises(ArtifactError):b.finish()

def test_original_failure_reproduced_corrected_math_preserves_all_other_checks():
    spec=importlib.util.spec_from_file_location('original_fixture',OLD/'tests/framework/test_temporal_cosine_aug5.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    log,cfg,a,b,v=m.fixture()
    log['H'][0]['H_state_sha256_before']='a'*64
    log['H'][0]['H_state_sha256_after']='b'*64
    from tbps.temporal_cosine.audit_math import audit_attraction as broken
    from tbps.temporal_cosine.views import ViewSettings
    from dataclasses import asdict
    args=(log,cfg,None,None,a,b,v,asdict(ViewSettings()))
    with pytest.raises(ArtifactError,match='H policy continuity'):broken(*args,train_pids=list(range(8)))
    out=audit_attraction(*args,train_pids=list(range(8)),h_legacy_before='a'*64,h_legacy_after='b'*64)
    assert out['G_view_terms_independently_recomputed']==5 and out['H_view_terms_independently_recomputed']==10
    log['H'][0]['SCST_loss']+=.1
    with pytest.raises(ArtifactError):audit_attraction(*args,train_pids=list(range(8)),h_legacy_before='a'*64,h_legacy_after='b'*64)
