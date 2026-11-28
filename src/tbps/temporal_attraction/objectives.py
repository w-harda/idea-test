"""上一轮同模态 KL 排斥、上一轮跨模态 KL 吸引及干净图像余弦排斥。"""
from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F
from tbps.attraction.objectives import Settings as BaseSettings, ProfileKL as BaseProfileKL
from tbps.attraction.objectives import require, scalars

@dataclass(frozen=True)
class Settings(BaseSettings):
    clean_cosine_weight: float = 1.

    def __post_init__(self):
        super().__post_init__()
        require(type(self.clean_cosine_weight) in (int,float)
                and math.isfinite(self.clean_cosine_weight) and self.clean_cosine_weight >= 0,
                'finite nonnegative clean cosine weight')

class ProfileKL(BaseProfileKL):
    def to(self,device):
        return ProfileKL(self.anchors.to(device), self.settings)

class TemporalProfile:
    def __init__(self, profile, previous, cosine_reference=None):
        self.profile=profile
        self.anchors=profile.anchors
        self.settings=profile.settings
        self.previous=previous.detach().clone()
        self.cosine_reference=None if cosine_reference is None else cosine_reference.detach().clone()

    def terms(self,current,clean,partner):
        previous=self.previous.to(current)
        clean_image=clean.detach() if self.cosine_reference is None else self.cosine_reference.to(current)
        require(previous.shape==current.shape==clean_image.shape, 'frozen row-aligned temporal references')
        # The inherited baseline is constant during G updates and cancels in SCST advantages.
        terms=self.profile.terms(current,previous,partner)
        cosine=F.cosine_similarity(current,clean_image.detach(),dim=1)
        loss=terms['loss']+self.settings.clean_cosine_weight*cosine
        return {**terms,'clean_image_cosine':cosine,'loss':loss,'reward':-loss,
                'clean_cosine':cosine}
