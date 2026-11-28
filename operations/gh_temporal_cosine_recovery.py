"""独立恢复入口；不重跑原Smoke、不改变原源码/配置或FAIL。"""
from pathlib import Path
import argparse,sys,json,subprocess,os
ROOT=Path(__file__).resolve().parents[1]
OLD=Path('/home/lzf/ldx/projects/idea-test-tbps-gh-temporal-cosine-aug5-20261128')
sys.path.insert(0,str(OLD/'src'))
META=ROOT/'configs/framework/gh_temporal_cosine_recovery.server.json'
CTL=Path('/home/lzf/ldx/tmp/gh_temporal_cosine_recovery_20261128')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=('audit','supervise','status'))
    ap.add_argument('--scope',choices=('smoke','train'),default='smoke');ap.add_argument('--round',type=int)
    ap.add_argument('--allow-authorized-recovery',action='store_true');a=ap.parse_args()
    if a.action=='audit':
        from cosine_recovery.audit import run
        print(json.dumps(run(META,a.scope,a.round),ensure_ascii=False,indent=2))
    elif a.action=='supervise':
        if not a.allow_authorized_recovery:raise ValueError('explicit recovery launch required')
        from cosine_recovery.supervisor import run
        run(ROOT,OLD,META,CTL)
    else:
        for name in ('status.json','child.json','results_so_far.json'):
            p=CTL/name
            if p.exists():print(name,p.read_text())
        p=CTL/'child.json'
        if p.exists():
            v=json.loads(p.read_text());log=CTL/(v['label']+'.log')
            print('CHILD_EXISTS',Path('/proc',str(v['pid'])).exists())
            if log.exists():
                with log.open('rb') as h:
                    h.seek(max(0,log.stat().st_size-2800));print(h.read().decode(errors='replace'))
if __name__=='__main__':main()
