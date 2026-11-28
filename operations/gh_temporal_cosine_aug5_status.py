"""一次性只读状态查询；不启动、恢复、重试或持续监控实验。"""
from pathlib import Path
import json,datetime,os
ROOT=Path(__file__).resolve().parents[1]
CTL=Path('/home/lzf/ldx/tmp/gh_temporal_cosine_aug5_20261128')
def main():
    print(datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat())
    cfg=json.loads((ROOT/'configs/framework/gh_temporal_cosine_aug5.server.json').read_text())
    for p in [CTL/'status.json',CTL/'child.json',CTL/'handoff_completed.json',
              Path(cfg['controls']['smoke'])/'status.json',Path(cfg['controls']['train'])/'status.json',
              CTL/'results_so_far.json']:
        if p.exists():print(str(p),p.read_text())
    child=CTL/'child.json'
    if child.exists():
        c=json.loads(child.read_text());pid=c['pid'];print('CHILD_EXISTS',Path('/proc',str(pid)).exists())
        log=CTL/(c['label']+'.log')
        if log.exists():
            with log.open('rb') as h:
                h.seek(max(0,log.stat().st_size-3500))
                print('LATEST_LOG',h.read().decode(errors='replace'))
    else:
        p=Path('/home/lzf/ldx/tmp/gh_push_only_aug_v1_train_20261128/status.json')
        if p.exists():print('PUSH_ONLY_HANDOFF_PROGRESS',p.read_text())
if __name__=='__main__':main()
