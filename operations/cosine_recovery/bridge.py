"""分别验证tree和legacy连续链，并由SHA验证过的权重建立双摘要对应。"""
import hashlib
from pathlib import Path
import torch
from tbps.artifacts import ArtifactStore,sha_file
from tbps.temporal_cosine.objectives import require
from tbps.alternating.state import tree_sha
from tbps.alternating.parents import cpu_restore_only,no_optimizer_steps

def legacy_sha(state):
    digest=hashlib.sha256()
    for name,x in sorted(state.items()):
        digest.update(name.encode())
        digest.update(str((tuple(x.shape),x.dtype)).encode())
        digest.update(x.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()

def pair(state):return {'tree_sha':tree_sha(state),'legacy_sha':legacy_sha(state)}

class HashBridge:
    def __init__(self,initial,final,checkpoints,endpoint):
        self.initial,self.final,self.checkpoints=initial,final,checkpoints
        self.previous=dict(initial);self.endpoint=endpoint;self.rounds=[]
    def endpoints(self,log):
        require(log['round']==len(self.rounds)+1,'complete ordered dual-hash rounds')
        require(log['H_before']==self.previous['tree_sha'],'tree round chain unchanged')
        steps=[h for h in log['H'] if not h.get('fixed_NOOP')]
        require(bool(steps),'nonempty original H updates')
        before=self.previous['legacy_sha']
        require(steps[0]['H_state_sha256_before']==before,'legacy chain starts at verified previous state')
        for a,b in zip(steps,steps[1:]):
            require(a['H_state_sha256_after']==b['H_state_sha256_before'],'legacy H step continuity')
        after=steps[-1]['H_state_sha256_after']
        current={'tree_sha':log['H_after'],'legacy_sha':after}
        if log['round'] in self.checkpoints:
            require(current==self.checkpoints[log['round']],'checkpoint weights must bind both hash algorithms')
        if log['round']==self.endpoint:
            require(current==self.final,'last full state must bind both hash algorithms')
        self.previous=current;self.rounds.append(log['round'])
        return before,after
    def finish(self):
        require(self.rounds==list(range(1,self.endpoint+1)) and self.previous==self.final,
                'all dual-hash boundaries checked')
        return {'version':'cosine-H-dual-hash-audit-v2','rounds':self.rounds,
            'initial':self.initial,'latest':self.final,'checkpoint_bindings':self.checkpoints,
            'legacy_step_chain':True,'tree_round_chain':True,'historical_ledgers_modified':False}

def load_bridge(f,scope,endpoint):
    run=Path(f['outputs'][scope]);base=f['output_base']
    store=ArtifactStore(run,new_base=base);store.verify('initial_state')
    bs=ArtifactStore(run/'boundaries',new_base=base);bs.verify(f'round_{endpoint:04d}')
    files=[run/'initial_state/state.pt',run/'boundaries'/f'round_{endpoint:04d}/state.pt']
    points=[1] if scope=='smoke' else [n for n in f['test_rounds'] if n<=endpoint]
    cp=ArtifactStore(run/'checkpoints',new_base=base)
    for n in points:
        cp.verify(f'round_{n:02d}');files.append(run/'checkpoints'/f'round_{n:02d}/H.pt')
    with cpu_restore_only(files),no_optimizer_steps(),torch.no_grad():
        initial=pair(torch.load(files[0],map_location='cpu',weights_only=False)['H'])
        final=pair(torch.load(files[1],map_location='cpu',weights_only=False)['H'])
        checkpoints={n:pair(torch.load(p,map_location='cpu',weights_only=False)['state_dict']) for n,p in zip(points,files[2:])}
    return HashBridge(initial,final,checkpoints,endpoint)
