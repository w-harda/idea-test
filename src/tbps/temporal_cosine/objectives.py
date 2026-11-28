"""直接余弦历史Push/Pull；候选图库只用于身份绑定及独立排名奖励。"""
from dataclasses import dataclass, asdict
import math
import torch
from torch.nn import functional as F
from tbps.artifacts import ArtifactError

def require(ok, message):
    if not ok:
        raise ArtifactError(message)

@dataclass(frozen=True)
class Settings:
    pull_weight: float = 1.
    push_weight: float = 1.
    clean_cosine_weight: float = 1.
    rank_weight: float = 1.

    def __post_init__(self):
        require(all(type(v) in (int,float) and math.isfinite(v) and v >= 0
                    for v in asdict(self).values()), 'finite nonnegative cosine/rank weights')
        require(self.pull_weight+self.push_weight+self.clean_cosine_weight > 0,
                'nonempty cosine objective')

def rows(x, label):
    require(isinstance(x,torch.Tensor) and x.ndim==2 and x.shape[0]>0 and x.shape[1]>0
            and x.dtype in (torch.float32,torch.float64), 'floating [N,D] '+label)
    require(torch.isfinite(x).all() and (x.detach().norm(dim=1)>0).all(),
            'finite nonzero '+label)

class ProfileCosine:
    def __init__(self, anchors, settings):
        require(isinstance(settings,Settings), 'explicit cosine Settings required')
        rows(anchors,'gallery references')
        self.anchors=anchors.detach().clone()
        self.settings=settings

    def to(self,device):
        return ProfileCosine(self.anchors.to(device),self.settings)

class TemporalProfile:
    def __init__(self, profile, previous, cosine_reference=None):
        require(isinstance(profile,ProfileCosine),'explicit cosine profile')
        rows(previous,'previous representation')
        self.profile=profile
        self.anchors=profile.anchors
        self.settings=profile.settings
        self.previous=previous.detach().clone()
        if cosine_reference is not None:
            rows(cosine_reference,'clean image views')
        self.cosine_reference=None if cosine_reference is None else cosine_reference.detach().clone()

    def terms(self,current,clean,partner):
        rows(current,'current representation')
        clean_image=clean if self.cosine_reference is None else self.cosine_reference
        refs=[self.previous,partner,clean_image]
        for x in refs:
            rows(x,'reference')
            require(x.shape==current.shape and x.dtype==current.dtype,
                    'row-aligned references in same feature space/dtype')
        previous,partner,clean_image=[x.detach().to(current.device) for x in refs]
        push=F.cosine_similarity(current,previous,dim=1)
        pull=F.cosine_similarity(current,partner,dim=1)
        clean_cos=F.cosine_similarity(current,clean_image,dim=1)
        loss=(self.settings.push_weight*push-self.settings.pull_weight*pull
              +self.settings.clean_cosine_weight*clean_cos)
        return {'push_cosine':push,'pull_cosine':pull,'clean_image_cosine':clean_cos,
                'loss':loss,'reward':-loss}

def scalars(terms):
    return {k:float(v.detach().mean().cpu()) for k,v in terms.items()}
