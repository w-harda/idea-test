"""五视图、冻结上一轮参考、真实 G/H 更新及独立数学审计的 CPU 回归。"""
import copy
from tbps.artifacts import ArtifactStore,FileRef,read_json,sha_file,json_bytes
import math
from dataclasses import asdict
from types import SimpleNamespace
import pytest
import torch
from torch.nn import functional as F
from tbps.artifacts import ArtifactError, digest
from tbps.alternating.state import tree_sha
from tbps.temporal_cosine.objectives import Settings, ProfileCosine, TemporalProfile, scalars
from tbps.temporal_cosine.views import ViewSettings, recipe, apply_views
from tbps.temporal_cosine.audit_math import audit_attraction

@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    torch.set_num_threads(2)
    def denied(*args,**kw):
        raise AssertionError('CPU tests cannot initialize CUDA')
    monkeypatch.setattr(torch.cuda,'_lazy_init',denied)
    yield
    assert not torch.cuda.is_initialized()

def test_five_independent_views_replay_and_gradients():
    x=torch.rand(1,3,384,128,requires_grad=True)
    before=torch.get_rng_state().clone()
    p=recipe(ViewSettings(),'row',2,384,128)
    v=apply_views(x,p)
    assert p['view_names']==['original','local_1','local_2','global_1','global_2']
    assert v.shape==(5,3,384,128) and torch.equal(v[:1],x)
    assert torch.equal(v,apply_views(x,p)) and torch.equal(before,torch.get_rng_state())
    assert not torch.equal(v[1],v[2]) and not torch.equal(v[3],v[4])
    v.mean().backward()
    assert x.grad.norm()>0 and torch.isfinite(x.grad).all()
    tampered=copy.deepcopy(p)
    tampered['global_views'][1][0]['kind']='bad'
    with pytest.raises(ArtifactError):
        apply_views(x,tampered)

def test_exact_formula_and_references_do_not_receive_gradients():
    torch.manual_seed(3)
    anchors=torch.randn(7,4,requires_grad=True)
    previous=torch.randn(5,4,requires_grad=True)
    partner=torch.randn(5,4,requires_grad=True)
    clean_image=torch.randn(5,4,requires_grad=True)
    current=torch.randn(5,4,requires_grad=True)
    p=ProfileCosine(anchors,Settings())
    out=TemporalProfile(p,previous).terms(current,clean_image,partner)
    expected=(F.cosine_similarity(current,previous.detach())
              -F.cosine_similarity(current,partner.detach())
              +F.cosine_similarity(current,clean_image.detach()))
    torch.testing.assert_close(out['loss'],expected)
    out['loss'].mean().backward()
    assert current.grad.norm()>0
    assert all(x.grad is None for x in (previous,partner,clean_image,anchors))

def fixture():
    torch.manual_seed(12)
    anchors=F.normalize(torch.randn(8,4),dim=1)
    bank=F.normalize(torch.randn(8,5,4),dim=-1)
    previous=F.normalize(torch.randn(5,4),dim=1)
    texts=F.normalize(torch.randn(3,4),dim=1)
    cfg=asdict(Settings())
    profile=ProfileCosine(anchors,Settings())
    clean=F.normalize(torch.randn(5,4),dim=1);clean[0]=anchors[0]
    def terms(a,previous,partner,clean):
        values=TemporalProfile(profile,previous,clean).terms(a,clean,partner)
        return {**scalars(values),'per_view':[scalars({k:v[i:i+1] for k,v in values.items()}) for i in range(5)]}
    p=recipe(ViewSettings(),'r',2,384,128)
    gv=terms(bank[0],previous,texts[1:2].expand(5,-1),clean)
    rec={'phase':'joint','global':gv['loss'],'local':0.,'retain':0.,'total':gv['loss'],'finite_gradients':True,
         'G_gradient_l2':.5,'cumulative_linf':.01,
         'attraction':{'phase':'joint','image_feature':bank[0,0].tolist(),'view_features':bank[0].tolist(),'previous_view_features':previous.tolist(),
                       'clean_view_features':clean.tolist(),'view_linf':[.01]*5,**gv}}
    ident={'original_caption_sha256':'a'*64,'context_caption_sha256':'b'*64,'selected_g_ids':[],
           'scores':[],'source_space_sha256':'c'*64,'anchor_mapping_sha256':'d'*64}
    temporal={'previous_G':'G1','previous_H':'H1','reference_round':1,'previous_text':texts[1].tolist(),
              'previous_image_views':previous.tolist(),'clean_image':anchors[0].tolist(),'clean_views':clean.tolist()}
    g={'row_id':'r','G_before':'G1','G_after':'G2','K':0,'optimizer_steps':1,'records':[rec],
       'weights':{'lambda_global':1.,'lambda_local':1.,'lambda_retain':1.},
       'gradient_observations':[{'record':{k:v for k,v in rec.items() if k!='attraction'}}],
       'attraction':{'teacher_H_state':'H1','anchor_sha256':tree_sha(anchors),'candidate_count':8,
                     'settings':cfg,'condition_identity':digest(ident),'partner_text_feature':texts[1].tolist(),
                     'view_recipe':p,'clean_view_sha256':'e'*64},
       'temporal':{**temporal,'bootstrap':None,'reference_G_samples':5,'reference_encoder_samples':5}}
    hv=[terms(x[None].expand(5,-1),texts[1:2].expand(5,-1),previous,clean) for x in texts[1:]]
    h={'row_id':'r','optimizer_steps_this_step':1,'IRRA_text_samples':3,'gradient_norm':.1,
       'H_state_sha256_before':'H1','H_state_sha256_after':'H2','sequence_log_prob':-3.,
       'temporal':temporal,
       'attraction':{'teacher_G_state':'G1','current_bank_G_state':'G2','settings':cfg,'anchor_sha256':tree_sha(anchors),'candidate_count':8,
                     'R_sim_optimized':False,'R_rank_optimized':True,'positive_indices':[0],'paired_index':0,'text_features':texts.tolist(),
                     'partner_image_feature':previous[0].tolist(),'partner_view_features':previous.tolist(),
                     'view_bank_sha256':tree_sha(bank),'sampled':hv[0],'greedy':hv[1]}}
    scores=texts@bank[:,0].T
    margins=scores[:,0]-scores[:,1:].max(1).values
    raw=[]
    for i,(name,value) in enumerate(zip(('sampled','greedy'),hv),1):
        rank=float(margins[0]-margins[i])
        raw.append({'R_rank':rank})
        h[name+'_reward']={'total':value['reward']+rank,'cosine_reward':value['reward'],'R_rank':rank,
            **{k:value[k] for k in ('push_cosine','pull_cosine','clean_image_cosine')}}
    h['attraction']['old_rewards_diagnostic_only']=raw
    h['advantage']=h['sampled_reward']['total']-h['greedy_reward']['total']
    h['SCST_loss']=-h['advantage']*h['sequence_log_prob']
    ids=['r']+[str(i) for i in range(7)]
    inputs=[{'row':row,'input_sha256':'e'*64,'recipe_sha256':digest(recipe(ViewSettings(),row,2,384,128)),
             'feature_sha256':tree_sha(bank[i]),'view_linf':[.01]*5} for i,row in enumerate(ids)]
    log={'round':2,'G_before':'G1','G_after':'G2','H_before':'H1','H_after':'H2','condition_H_state':'H1','G':[g],'H':[h],
         'conditions':[{'row':'r','identity':ident}],'g_orders':[['r']],'h_orders':[['r']],
         'bank':{'ordered_train_ids':ids},'bank_view_inputs':inputs}
    return log,cfg,anchors,bank[:,0],bank

def test_independent_audit_recomputes_both_objectives_and_scst():
    report=audit_attraction(*fixture()[:2],None,None,*fixture()[2:],asdict(ViewSettings()),train_pids=list(range(8)))
    assert report['G_view_terms_independently_recomputed']==5
    assert report['H_view_terms_independently_recomputed']==10

@pytest.mark.parametrize('corrupt',['previous_round','previous_G','text','image','loss','H_partner','H_SCST','cosine','rank','rank_mask','clean_view'])
def test_audit_rejects_wrong_round_or_corrupted_terms(corrupt):
    log,cfg,a,b,v=fixture()
    g,h=log['G'][0],log['H'][0]
    if corrupt=='previous_round':g['temporal']['reference_round']=2
    if corrupt=='previous_G':g['temporal']['previous_G']='G2'
    if corrupt=='text':g['temporal']['previous_text'][0]+=.1
    if corrupt=='image':g['temporal']['previous_image_views'][1][0]+=.1
    if corrupt=='loss':g['records'][0]['global']+=.1
    if corrupt=='H_partner':h['attraction']['partner_view_features'][0][0]+=.1
    if corrupt=='H_SCST':h['SCST_loss']+=.1
    if corrupt=='rank':h['sampled_reward']['R_rank']+=.1
    if corrupt=='rank_mask':h['attraction']['positive_indices']=[1]
    if corrupt=='clean_view':h['temporal']=copy.deepcopy(h['temporal']);h['temporal']['clean_views'][2][0]+=.1
    if corrupt=='cosine':g['records'][0]['attraction']['clean_image_cosine']+=.1
    with pytest.raises(ArtifactError):
        audit_attraction(log,cfg,None,None,a,b,v,asdict(ViewSettings()),train_pids=list(range(8)))


def test_rolling_journal_retains_all_view_bank_bytes_before_retirement(tmp_path):
    from tbps.temporal_cosine.store import FreshJournal,read_ledger
    from tbps.alternating.formal_state import tensor_bytes
    base=tmp_path/'tbps-framework-gh-temporal-cosine-aug5-20261128';run=base/'train';j=FreshJournal(run,'f'*64,base)
    state={'G':{'v':torch.ones(1)},'H':{'v':torch.ones(1)},'parents':{'source':'fixed'},'cursor':{'round':0}};j.initialize({'fixture':True},state)
    for i in (1,2):
        j.begin(i,state);state=copy.deepcopy(state);state['cursor']['round']=i;state['G']['v'].add_(1)
        bank=ArtifactStore(run/'B'/f'bank_{i}',new_base=base);views=torch.randn(2,5,4)
        bank.publish('completed',{'features.pt':tensor_bytes(views[:,0].clone()),'view_features.pt':tensor_bytes(views),
            'view_inputs.json':json_bytes({'entries':[{'row':'r','fixture':True}]}),'identity.json':json_bytes({'round':i})},{'G':tree_sha(state['G'])})
        io=ArtifactStore(run/'round_io'/f'round_{i:04d}',new_base=base);action={'original':'caption','adversarial':'caption','K':0,'edits':[],'native_action':{'fixed_NOOP':True}}
        io.publish('rollout_0000',{'action.json':json_bytes(action)},{})
        ledger={'round':i,'G':[],'H':[],'conditions':[{'row':'r'}],'g_orders':[['r']],'bank':{'g_state_sha256':tree_sha(state['G'])}}
        ref=bank.root/'completed/manifest.json';j.commit(i,state,ledger,FileRef(str(ref),sha_file(ref)))
    first=read_ledger(run/'ledgers/round_0001/ledger.json')
    assert not (run/'B/bank_1').exists() and list(first['conditions'])[0]['G_rollout']==action
    assert sha_file(run/'ledgers/round_0001/bank_view_features.pt')==first['bank_view_features_sha256']==first['bank_manifest_snapshot']['files_sha256']['view_features.pt']
    assert first['bank_view_inputs']==[{'row':'r','fixture':True}]
    restored,_=j.load_latest(state['parents']);assert tree_sha(restored)==tree_sha(state)


def test_latest_three_view_budget_recipe_replay_under_CPU_no_model_guard(tmp_path):
    from tbps.temporal_cosine.audit_math import audit_view_bank
    from tbps.alternating.formal_state import tensor_bytes
    from tbps.alternating.parents import cpu_restore_only,no_optimizer_steps
    base=tmp_path/'tbps-framework-fixture';root=base/'train';bank=ArtifactStore(root/'B/bank_1',new_base=base);features=[];inputs=[]
    for i,row in enumerate(('r1','r2')):
        original=torch.rand(1,3,384,128);plan=recipe(ViewSettings(),row,1,384,128);clean=apply_views(original,plan);v=F.normalize(torch.randn(5,4),dim=1)
        payload={'original':original,'adversarial':original.clone(),'effective_delta':torch.zeros_like(original),'feature':v[:1].clone(),
            'augmented_original':clean[1:].clone(),'augmented_adversarial':clean[1:].clone(),'augmented_effective_delta':torch.zeros_like(clean[1:]),'view_features':v}
        bank.publish(f'image_{i:04d}',{'data.pt':tensor_bytes(payload),'metadata.json':json_bytes({'view_recipe':plan})},{})
        features.append(v);inputs.append({'row':row,'input_sha256':tree_sha(clean),'recipe_sha256':digest(plan),'feature_sha256':tree_sha(v),'view_linf':[0.]*5})
    bank.publish('completed',{'view_features.pt':tensor_bytes(torch.stack(features))},{})
    allowed=list(bank.root.glob('image_*/data.pt'))+[bank.root/'completed/view_features.pt']
    with cpu_restore_only(allowed),no_optimizer_steps(),torch.no_grad():
        report=audit_view_bank(root,{'round':1,'bank_view_inputs':inputs},{'prototype':{'train_ids':['r1','r2']},'output_base':str(base)})
    assert report['total_view_images']==10 and report['exact_recipe_pixel_replay'] and report['image_budget_tolerance']==0


@pytest.mark.parametrize('term,field,sign',[
    ('push_weight','push_cosine',-1),
    ('pull_weight','pull_cosine',1),
    ('clean_cosine_weight','clean_image_cosine',-1)])
def test_each_term_moves_in_requested_direction_without_KL(term,field,sign):
    settings=Settings(**{k:float(k==term) for k in ('push_weight','pull_weight','clean_cosine_weight')})
    current=torch.tensor([[.3,.4,.5]],requires_grad=True)
    prior=torch.tensor([[1.,0.,0.]],requires_grad=True)
    partner=torch.tensor([[0.,1.,0.]],requires_grad=True)
    clean=torch.tensor([[0.,0.,1.]],requires_grad=True)
    profile=TemporalProfile(ProfileCosine(torch.eye(3),settings),prior)
    before=profile.terms(current,clean,partner)
    gradient,=torch.autograd.grad(before['loss'].mean(),current)
    after=profile.terms(current-.01*gradient,clean,partner)
    assert sign*(after[field]-before[field]).item()>0
    assert all(x.grad is None for x in (prior,partner,clean))
    assert not any('kl' in k for k in before)


def test_no_candidate_or_temperature_dependency_and_average_before_feature_pooling():
    torch.manual_seed(13)
    args=[torch.randn(5,4) for _ in range(4)]
    current,previous,partner,clean=args
    out=TemporalProfile(ProfileCosine(torch.randn(7,4),Settings()),previous).terms(current,clean,partner)
    other=TemporalProfile(ProfileCosine(torch.randn(11,4),Settings()),previous).terms(current,clean,partner)
    torch.testing.assert_close(out['loss'],other['loss'],rtol=0,atol=0)
    wrong=(F.cosine_similarity(current.mean(0)[None],previous.mean(0)[None])
           -F.cosine_similarity(current.mean(0)[None],partner.mean(0)[None])
           +F.cosine_similarity(current.mean(0)[None],clean.mean(0)[None]))
    assert abs(out['loss'].mean().item()-wrong.item())>1e-3
    with pytest.raises(TypeError):Settings(temperature=.07)
    with pytest.raises(ArtifactError):Settings(rank_weight=float('nan'))
    with pytest.raises(ArtifactError):Settings(push_weight=-1)
    with pytest.raises(ArtifactError):TemporalProfile(ProfileCosine(torch.eye(4),Settings()),previous).terms(torch.zeros(5,4),clean,partner)
