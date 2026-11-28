"""三头SCST使用负余弦损失与当前Train图库排名下降奖励。"""
from dataclasses import dataclass,asdict
import torch
from .objectives import scalars,require

@dataclass(frozen=True)
class AlignmentReward:
    total:float
    cosine_reward:float
    R_rank:float
    push_cosine:float
    pull_cosine:float
    clean_image_cosine:float

class BoundAlignmentReward:
    def __init__(self,base,profile,partner_image):
        self.base,self.runtime,self.profile=base,base.runtime,profile
        self.partner=partner_image.detach().clone()

    def evaluate_many(self,original,variants):
        # 原绑定器核验Train身份、Unicode编辑及原文/采样/贪心三次编码。
        raw=self.base.evaluate_many(original,variants)
        self.features=self.base.features.detach().clone()
        require(len(self.features)==3 and len(raw)==2,'original/sample/greedy only')
        require(self.partner.shape==(5,self.features.shape[1]),'five previous G paired views')
        self.raw_rewards=[asdict(v) for v in raw]
        self.alignment=[]
        rewards=[]
        for current,rank in zip(self.features[1:],raw):
            terms=self.profile.terms(current[None].expand(5,-1),self.features[:1].expand(5,-1),self.partner)
            values=scalars(terms)
            values['per_view']=[scalars({k:v[j:j+1] for k,v in terms.items()}) for j in range(5)]
            self.alignment.append(values)
            cosine=values['reward']
            rewards.append(AlignmentReward(cosine+self.profile.settings.rank_weight*rank.R_rank,
                cosine,rank.R_rank,values['push_cosine'],values['pull_cosine'],values['clean_image_cosine']))
        return tuple(rewards)

    def diagnostics(self):
        ctx=self.base.evaluator.gallery
        return {**self.base.diagnostics(),'attraction':{
            'sampled':self.alignment[0],'greedy':self.alignment[1],
            'old_rewards_diagnostic_only':self.raw_rewards,
            'R_sim_optimized':False,'R_rank_optimized':self.profile.settings.rank_weight>0,
            'objective':'direct_cosine_previous_partners_plus_current_bank_rank_drop',
            'candidate_count':len(self.profile.anchors),
            'positive_indices':torch.where(ctx.positive_mask)[0].tolist(),
            'paired_index':ctx.paired_index,
            'text_features':self.features.tolist(),
            'partner_image_feature':self.partner[0].tolist(),'partner_view_features':self.partner.tolist()}}

def train_step(phase,policy,optimizer,example,sampler,bind_reward,step,row_id,profile,partner_image):
    def reward(k):return BoundAlignmentReward(bind_reward(k),profile,partner_image)
    return phase.train_step(policy,optimizer,example,sampler,reward,step,row_id)
