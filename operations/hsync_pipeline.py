"""固定HSync科学源码的新服务器60轮入口；默认plan，不隐式执行GPU任务。"""
from pathlib import Path
import argparse,fcntl,hashlib,json,os,subprocess,sys,time,socket
ROOT=Path(__file__).resolve().parents[1]
SCIENCE=Path('/home/lzf/ldx/projects/idea-test-tbps-gh-fixed-jvp-hsync-aug-v1-20261204')
CFG=SCIENCE/'configs/framework/gh_fixed_jvp_hsync_aug_v1_attempt2.server.json'
PY='/home/lzf/ldx/envs/tbps-image/bin/python'
ENTRY=ROOT/'operations/gh_hsync_nvml_entry.py'
SHA='658bca44f9a1f10fda5ab0aa28e5b30ba9dc146694c74bc64c205a33b09da6c4'
OUT=Path('/home/lzf/ldx/outputs/tbps-framework-gh-fixed-jvp-hsync-aug-v1-attempt2-20261204')

def plan():
    jobs=[('smoke',['--action','smoke','--allow-gpu'],0,OUT/'smoke/generated'),
          ('smoke_audit',['--action','audit','--scope','smoke'],0,OUT/'smoke_cpu_audit/completed'),
          ('joint_smoke',['--action','test-smoke','--round','1','--allow-gpu'],0,OUT/'test/smoke/completed'),
          ('joint_smoke_audit',['--action','test-smoke-audit','--round','1'],0,OUT/'test/smoke/cpu_audit/completed')]
    for n in (10,20,30,40,50,60):
        args=['--action','train','--allow-gpu']
        if n>10:args+=['--resume']
        if n<60:args+=['--stop-after-round',str(n)]
        jobs += [(f'train_{n}',args,3 if n<60 else 0,OUT/('train/stopped_'+str(n) if n<60 else 'train/generated')),
                 (f'audit_train_{n}',['--action','audit','--scope','train','--round',str(n)],0,OUT/f'train_cpu_audit/round_{n:02d}/completed'),
                 (f'test_{n}',['--action','test','--round',str(n),'--allow-gpu'],0,OUT/f'test/round_{n:02d}/completed'),
                 (f'audit_test_{n}',['--action','test-audit','--round',str(n)],0,OUT/f'test/round_{n:02d}/cpu_audit/completed'),
                 (f'report_{n}',['--action','report','--round',str(n)],0,OUT/f'comparison/through_{n:02d}')]
    return jobs

def write(path,data):
    tmp=path.with_suffix('.pending');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2));os.replace(tmp,path)

def run(control,mode):
    if hashlib.sha256(CFG.read_bytes()).hexdigest()!=SHA:raise RuntimeError('fixed science config SHA mismatch')
    if mode=='fresh' and any((OUT/p).exists() for p in ('smoke','train','test')):raise RuntimeError('fresh destination consumed; no overwrite/re-initialization')
    sys.path.insert(0,str(SCIENCE/'src'))
    from tbps.artifacts import ArtifactStore,sha_file,read_json
    f=read_json(CFG)
    for p,h in {**f['producers'],**f['runtime_pins'],**f['tools']}.items():
        if sha_file(p)!=h:raise RuntimeError('frozen source mismatch: '+p)
    control=Path(control);control.mkdir(parents=True,exist_ok=False)
    env={**os.environ,'PYTHONPATH':str(SCIENCE/'src'),'PYTHONDONTWRITEBYTECODE':'1','MPLCONFIGDIR':str(control/'matplotlib'),'XDG_CACHE_HOME':str(control/'cache'),'CUDA_CACHE_PATH':str(control/'cuda_cache')}
    with (control/'execution.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(control/'started.json',{'host':socket.gethostname(),'pid':os.getpid(),'mode':mode,'config_sha256':SHA,'source_commit':'12cc96cd39676e13807dc8564d48fff06cf095fa','launcher_sha256':sha_file(__file__),'resource_observer_sha256':sha_file(ENTRY),'time':time.time()})
        def stage(label,args,expected):
            write(control/'status.json',{'phase':label,'time':time.time(),'target_round':60})
            with (control/(label+'.log')).open('x') as log:
                p=subprocess.Popen([PY,'-u','-B',str(ENTRY),'--config',str(CFG),*args],cwd=SCIENCE,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                write(control/'child.json',{'pid':p.pid,'label':label,'time':time.time()});rc=p.wait()
            (control/(label+'.exit')).write_text(str(rc)+'\n')
            if rc!=expected:raise RuntimeError(f'{label}: exit {rc}, expected {expected}; no retry')
        try:
            stage('cpu_preflight',['--action','preflight','--scope','train'],0)
            for label,args,expected,artifact in plan():
                if (artifact/'manifest.json').exists():
                    ArtifactStore(artifact.parent,new_base=OUT).verify(artifact.name)
                    continue
                if any((OUT/'train').glob('FAIL*')) or any((OUT/'smoke').glob('FAIL*')):raise RuntimeError('historical failure retained; no auto-retry')
                if mode=='resume' and label.startswith('train_') and '--resume' not in args and (OUT/'train').exists():args=[*args,'--resume']
                stage(label,args,expected)
                ArtifactStore(artifact.parent,new_base=OUT).verify(artifact.name)
                if label.startswith('audit_test_'):
                    rows=[]
                    for n in (10,20,30,40,50,60):
                        p=OUT/f'test/round_{n:02d}/cpu_audit/completed/report.json'
                        if p.exists():rows.append(read_json(p))
                    write(control/'results_so_far.json',rows)
            rows=json.loads((control/'results_so_far.json').read_text())
            if len(rows)!=6:raise RuntimeError('six audited results required')
            write(control/'status.json',{'phase':'SUCCESS_60_ROUNDS_SIX_JOINT_TESTS','time':time.time(),'endpoint':60})
        except BaseException as exc:
            write(control/'status.json',{'phase':'FAIL_STOPPED_NO_RETRY','error':repr(exc),'time':time.time()});raise

def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['plan','run','status'],nargs='?',default='plan');ap.add_argument('--mode',choices=['fresh','resume'],default='fresh');ap.add_argument('--control',default='/home/lzf/ldx/tmp/hsync_release_v1_run');ap.add_argument('--allow-gpu',action='store_true');a=ap.parse_args()
    if a.action=='plan':print(json.dumps([{'stage':n,'args':args,'expected_exit':rc,'receipt':str(p)} for n,args,rc,p in plan()],indent=2));return
    if a.action=='status':
        for name in ['status.json','child.json','results_so_far.json']:
            p=Path(a.control)/name;print(name,p.read_text() if p.exists() else 'NOT_STARTED')
        p=Path('/home/lzf/ldx/tmp/gh_fixed_jvp_hsync_aug_v1_attempt2_train_20261204/status.json');print('training',p.read_text() if p.exists() else 'NOT_STARTED');return
    if not a.allow_gpu:ap.error('run requires --allow-gpu; plan is read-only default')
    run(a.control,a.mode)
if __name__=='__main__':main()
