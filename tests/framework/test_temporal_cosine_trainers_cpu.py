"""三视图输入/真实G K+1/H三头SCST、独立数值和预算审计。"""
import copy,hashlib,math,importlib.util,json
from pathlib import Path
from types import SimpleNamespace
from dataclasses import asdict
import pytest
import torch
from torch.nn import functional as F
from tbps.artifacts import ArtifactError,ArtifactStore,FileRef,read_json,sha_file,json_bytes,digest
from tbps.alternating.state import tree_sha
from tbps.temporal_cosine.objectives import Settings,ProfileCosine,TemporalProfile,scalars
from tbps.temporal_cosine.views import ViewSettings,recipe,apply_views,transform,OPS
from tbps.temporal_cosine.backend import AttractionBackend
from tbps.temporal_cosine.audit_math import audit_attraction
ROOT=Path(__file__).resolve().parents[2];CFG=ROOT/'configs/framework/gh_temporal_cosine_aug5.server.json'

@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    def deny(*a,**k):raise AssertionError('CPU verification attempted CUDA')
    monkeypatch.setattr(torch.cuda,'_lazy_init',deny);torch.set_num_threads(2)
    yield
    assert not torch.cuda.is_initialized()

def bindings(ids,bank,round_index=1):
    return [{'row':row,'input_sha256':'e'*64,'recipe_sha256':digest(recipe(ViewSettings(),row,round_index,384,128)),
        'feature_sha256':tree_sha(bank[i]),'view_linf':[.01]*5} for i,row in enumerate(ids)]

@pytest.fixture(scope='module')
def native():
    from tbps.temporal_cosine.sources import load
    from tbps.alternating.fresh_sources import fresh_bundle
    from tbps.alternating.native_sources import native_session,strict_import_preflight
    f,c=load(CFG,'smoke');strict_import_preflight(c);b=fresh_bundle(f,c)
    with native_session(c,reuse=b.modules) as session:yield f,c,b,session

class TinyG(torch.nn.Module):
    def __init__(self):super().__init__();self.v=torch.nn.Parameter(torch.tensor([.001,-.001,.0005])[None,:,None,None])
    def forward(self,x):
        out=self.v.tanh().expand_as(x)
        if out.requires_grad:out.retain_grad()
        self.last=out
        return out
class TinyEncoder(torch.nn.Module):
    def __init__(self):super().__init__();self.register_buffer('w',torch.randn(3,512))
    def forward(self,x):return F.normalize(x.mean((2,3))@self.w,dim=1)

@pytest.mark.parametrize('k',[0,1,3,7])
def test_real_G_K_plus_one_all_five_views_receive_gradient_and_frozen_teachers(native,k):
    f,c,bundle,session=native;entries=read_json(c['prototype']['g_manifest'])['entries'];entry=next(e for e in entries if e['role']=='train' and e['K']==k)
    row=entry['row_id'];condition=torch.load(entry['tensor_path'],map_location='cpu',weights_only=True)
    b=AttractionBackend.__new__(AttractionBackend);b.c=c;b.p=c['prototype'];b.bundle=bundle;b.native=bundle.bindings
    b.g=TinyG();b.ga=torch.optim.Adam(b.g.parameters(),lr=.0002);b.h=bundle.h.eval().requires_grad_(False)
    b.encoder=TinyEncoder().eval();enc=tree_sha(b.encoder.state_dict());teacher=tree_sha(b.h.state_dict())
    b.grant=SimpleNamespace(validate=lambda *a:None);b.cursor={'g_updates':0};b.round_index=1;b.view_settings=ViewSettings()
    b.clean=F.normalize(torch.randn(2048,512),dim=1);b.anchor_sha=tree_sha(b.clean);b.profile_g=ProfileCosine(b.clean,Settings())
    x=.2+.6*torch.rand(1,3,384,128);b.image=lambda _:x
    b.previous_generator=copy.deepcopy(b.g).eval().requires_grad_(False)
    b.previous_g_sha=b.g_fingerprint();b.previous_h_sha=b.h_fingerprint();b.temporal_rows={};b.counts={'G_reference':0};b.c['smoke']['max_G_reference_samples']=40
    ident={'original_caption_sha256':'a'*64,'context_caption_sha256':'b'*64,'selected_g_ids':list(condition['selected_instance_ids']),'scores':condition['S_raw'].tolist(),'source_space_sha256':'c'*64,'anchor_mapping_sha256':'d'*64}
    cond=SimpleNamespace(payload=condition,identity=SimpleNamespace(key=digest(ident)));log=b.g_update(row,cond);log['row_id']=row
    assert log['optimizer_steps']==k+1==b.cursor['g_updates'] and log['G_input_view_samples']==5*(k+1)
    assert tree_sha(b.h.state_dict())==teacher and tree_sha(b.encoder.state_dict())==enc
    assert tree_sha(b.previous_generator.state_dict())==b.previous_g_sha
    assert all(p.grad is None and not p.requires_grad for p in b.h.parameters())
    assert all(b.g.last.grad[j].norm()>0 for j in range(5))
    for rec in log['records']:
        v=rec['attraction'];assert len(v['view_linf'])==5 and max(v['view_linf'])<=8/255
        assert math.isclose(rec['global'],sum(x['loss'] for x in v['per_view'])/5,abs_tol=1e-5)
        assert math.isclose(rec['total'],rec['global']+rec['local']+rec['retain'],abs_tol=1e-5)
    bank=b.clean[:,None].expand(-1,5,-1).clone();ins=bindings(b.p['train_ids'],bank);ins[b.p['train_ids'].index(row)]['input_sha256']=log['attraction']['clean_view_sha256']
    ledger={'round':1,'G':[log],'H':[],'conditions':[{'row':row,'identity':ident}],'g_orders':[[row]],'h_orders':[[]],
        'G_before':log['G_before'],'G_after':log['G_after'],'H_before':b.h_fingerprint(),'condition_H_state':b.h_fingerprint(),'bank':{'ordered_train_ids':b.p['train_ids']},'bank_view_inputs':ins}
    report=audit_attraction(ledger,c['attraction'],None,None,b.clean,b.clean,bank,c['augmentation'])
    assert report['G_view_terms_independently_recomputed']==5*(k+1)


def test_native_H_three_heads_mean_five_previous_G_partners_and_scst_once(native):
    f,c,bundle,session=native;h=copy.deepcopy(bundle.h).requires_grad_(True);m=bundle.bindings
    entries=read_json(Path(c['prototype']['history_root'])/'qualification/train.json')['entries'];found=None
    for e in entries[:64]:
        if not e['eligible'] or len(e['attributes'])<2:continue
        ex=m.get('formal_training.data').example_from(e)
        with torch.no_grad():greedy=h.rollout(ex,'greedy').adversarial
        for seed in range(1000,1064):
            with torch.no_grad():out=h.rollout(ex,'sample',torch.Generator().manual_seed(seed))
            active={d['head'] for d in out.decisions if len(d['legal_indices'])>1}
            if out.edits and out.adversarial!=greedy and active=={'attribute','position','replacement'}:found=(e,ex,seed);break
        if found:break
    assert found is not None;e,ex,seed=found;rtmod=m.get('formal_training.runtime')
    class Runtime:
        def __init__(self):self.probe=bundle.probe;self.samples={'G':0,'clean':0,'adv':0,'text':0}
        def assert_frozen(self):pass
        def encode_text(self,texts):
            self.samples['text']+=len(texts);rows=[]
            for text in texts:
                seed=int.from_bytes(hashlib.sha256(text.encode()).digest()[:4],'little');rows.append(torch.randn(512,generator=torch.Generator().manual_seed(seed)))
            self.last_features=F.normalize(torch.stack(rows),dim=1);return self.last_features
    rt=Runtime();clean=F.normalize(torch.randn(4,512),dim=1);views=F.normalize(torch.randn(4,5,512),dim=-1);adv=views[:,0].clone()
    context=rtmod.TrainGallery(clean,adv,torch.tensor([True,False,False,False]),0,'train',('train',)*4,'train',('train',)*4)
    row=e['identity']['row_id'];query=SimpleNamespace(caption=ex.caption);b=AttractionBackend.__new__(AttractionBackend)
    b.c=c;b.p={'train_ids':[row,'fixture-1','fixture-2','fixture-3']};b.native=m;b.grant=SimpleNamespace(validate=lambda *a:None);b.cursor={'h_visits':0,'h_updates':0};b.entries={row:e}
    b.h=h;b.ha=torch.optim.Adam(h.parameters(),lr=.0001);b.sampler=torch.Generator().manual_seed(seed);b.catalog=SimpleNamespace(get_train=lambda r:query)
    b.current_features=adv;b.current_view_features=views;b.view_bank_sha=tree_sha(views);b.clean=clean;b.anchor_sha=tree_sha(clean);b.profile_cpu=ProfileCosine(clean,Settings())
    b.g=TinyG().requires_grad_(False);before=tree_sha(b.g.state_dict());bank=SimpleNamespace(g_state_sha256=b.g_fingerprint(),adversarial_sha256=tree_sha(adv));b.last_bank=bank
    b.runtime=rt;b.reward=SimpleNamespace(bind=lambda q,r,example,k:rtmod.FreshReward(context,q,example,k,r))
    prior_text=rt.encode_text([ex.caption]).clone()
    prior_images=F.normalize(torch.randn(5,512),dim=1)
    clean_views=F.normalize(torch.randn(5,512),dim=1);clean_views[0]=clean[0]
    b.previous_g_sha='prior-G';b.previous_h_sha=tree_sha(h.state_dict());b.round_index=2;b.view_settings=ViewSettings()
    b.temporal_rows={row:{'text':prior_text,'image':prior_images,'clean_image':clean[:1],'clean_views':clean_views,
                         'recipe':recipe(b.view_settings,row,2,384,128)}}
    rt.samples['text']=0
    log=b.h_update(row,bank)
    assert all(hasattr(h,name) for name in ('attribute_head','position_head','replacement_head'))
    assert log['optimizer_steps_this_step']==1 and b.cursor=={'h_visits':1,'h_updates':1} and rt.samples['text']==3
    assert tree_sha(b.g.state_dict())==before and all(p.grad is None for p in b.g.parameters())
    expected=TemporalProfile(b.profile_cpu,prior_text.expand(5,-1),clean_views).terms(rt.last_features[1:2].expand(5,-1),rt.last_features[:1].expand(5,-1),prior_images)['reward'].mean().item()
    scores=rt.last_features@adv.T
    margins=scores[:,0]-scores[:,1:].max(1).values
    actual_rank=float(margins[0]-margins[1])
    assert math.isclose(log['sampled_reward']['R_rank'],actual_rank,abs_tol=1e-6)
    expected+=actual_rank
    assert math.isclose(log['sampled_reward']['total'],expected,abs_tol=1e-6) and log['gradient_norm']>0
    for name in ('sampled','greedy'):
        action=log[name];words=[m.get('contracts').word_at(ex.caption,x['position']) for x in action['edits']];assert len(words)==len(set(words)) and len(words)<=action['budget_k']
    assert log['temporal']['previous_G']=='prior-G'
    assert log['temporal']['clean_views']==clean_views.tolist()
    assert log['attraction']['R_rank_optimized'] is True
    assert all(log['group_gradient_norm'][head]>0 for head in ('attribute_head','position_head','replacement_head')), (log['group_gradient_norm'],log['sampled']['decisions'])
    assert math.isclose(log['advantage'],log['sampled_reward']['total']-log['greedy_reward']['total'],abs_tol=1e-6)
    assert log['attraction']['partner_view_features']==prior_images.tolist()
    assert log['attraction']['partner_view_features']!=views[0].tolist()
    with pytest.raises(ArtifactError):b.h_update(row,SimpleNamespace(g_state_sha256='stale',adversarial_sha256='stale'))
    with torch.no_grad():b.g.v.add_(.001)
    with pytest.raises(ArtifactError,match='stale G parameters'):b.h_update(row,bank)
