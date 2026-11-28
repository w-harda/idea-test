"""暂停交接后单次Smoke→60轮→六Joint；真实失败停止，不自动重试。"""
from pathlib import Path
import argparse,fcntl,json,os,subprocess,time,traceback
ROOT=Path(__file__).resolve().parents[1]
PY='/home/lzf/ldx/envs/tbps-image/bin/python'
CFG=ROOT/'configs/framework/gh_temporal_cosine_aug5.server.json'
CTL=Path('/home/lzf/ldx/tmp/gh_temporal_cosine_aug5_20261128')

def proc_state(pid,proc=Path('/proc')):
    try:return (proc/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[0]
    except FileNotFoundError:return None

def require(ok,message):
    if not ok:raise RuntimeError(message)

def check_return(label,rc,expected):
    require(rc==expected,f'{label} exit {rc}, expected {expected}; stopped without retry')

def atomic(path,value):
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));os.replace(tmp,path)

def await_handoff(status):
    handoff=json.loads((CTL/'handoff.json').read_text())
    sup,pid=handoff['supervisor_pid'],handoff['training_pid']
    while True:
        require(proc_state(sup) in (None,'T','t','Z'),'Push-only supervisor must stay paused')
        state=proc_state(pid)
        if state in (None,'Z'):break
        status('WAIT_PUSH_ONLY_COMMITTED_BOUNDARY',old_training_pid=pid,old_supervisor_pid=sup)
        time.sleep(5)
    from tbps.artifacts import ArtifactStore,read_json,sha_file
    base=Path('/home/lzf/ldx/outputs/tbps-framework-gh-push-only-aug-v1-20261128')
    run=base/'train'
    store=ArtifactStore(run,new_base=base)
    manifest=store.verify('stopped_10')
    report=read_json(run/'stopped_10/report.json')
    require(report['status']=='STOPPED_COMMITTED_BOUNDARY' and report['cursor']['round']==10
        and report['configuration_sha256']==handoff['old_configuration_sha256'],
        'exact preserved Push-only round10 boundary receipt required')
    boundary=ArtifactStore(run/'boundaries',new_base=base)
    boundary.verify('round_0010');boundary.verify('stopped_0010')
    checkpoint=ArtifactStore(run/'checkpoints',new_base=base).verify('round_10')
    atomic(CTL/'handoff_completed.json',{'phase':'PUSH_ONLY_PAUSED_AT_ROUND_10',
        'time':time.time(),'old_supervisor_pid':sup,'old_training_pid':pid,
        'old_cursor':report['cursor'],'old_configuration_sha256':report['configuration_sha256'],
        'boundary_manifest_sha256':sha_file(run/'boundaries/round_0010/manifest.json'),
        'checkpoint_manifest_sha256':sha_file(run/'checkpoints/round_10/manifest.json'),
        'resume_command':handoff['resume_supervisor_command'],'old_artifacts_preserved':True})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--allow-authorized-pipeline',action='store_true');a=ap.parse_args()
    require(a.allow_authorized_pipeline,'explicit complete pipeline authorization required')
    CTL.mkdir(parents=True,exist_ok=True)
    with (CTL/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        configuration=json.loads(CFG.read_text())
        require(all(configuration['authorization'][k] for k in ('GPU_experiment','automatic_training',
            'fresh_sixty_rounds','new_Test','six_Joint_Tests_after_prefix_audit')),'frozen user launch authorization')
        from tbps.artifacts import sha_file
        identity={'pid':os.getpid(),'ppid':os.getppid(),'pgid':os.getpgid(0),'sid':os.getsid(0),
            'tty':os.ttyname(0) if os.isatty(0) else None,'configuration_sha256':sha_file(CFG),
            'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'time':time.time()}
        with (CTL/'started.json').open('x') as out:json.dump(identity,out,indent=2)
        env={**os.environ,'PYTHONPATH':str(ROOT/'src'),'PYTHONDONTWRITEBYTECODE':'1',
            'MPLCONFIGDIR':str(CTL/'matplotlib'),'XDG_CACHE_HOME':str(CTL/'cache'),'CUDA_CACHE_PATH':str(CTL/'cuda_cache')}
        def status(phase,**extra):
            atomic(CTL/'status.json',{**identity,'phase':phase,'time':time.time(),**extra})
            print(phase,json.dumps(extra),flush=True)
        def child(label,args,expected=0):
            status(label)
            with (CTL/(label+'.log')).open('x') as out:
                p=subprocess.Popen([PY,'-u','-B',str(ROOT/'operations/gh_temporal_cosine_aug5.py'),
                    '--config',str(CFG),*args],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT)
                atomic(CTL/'child.json',{'pid':p.pid,'label':label,'time':time.time()})
                rc=p.wait()
            (CTL/(label+'.exit')).write_text(str(rc)+'\n')
            check_return(label,rc,expected)
        try:
            await_handoff(status)
            child('01_smoke',['--action','smoke','--allow-gpu'])
            child('02_smoke_audit',['--action','audit','--scope','smoke'])
            child('03_joint_smoke',['--action','test-smoke','--round','1','--allow-gpu'])
            child('04_joint_smoke_audit',['--action','test-smoke-audit','--round','1'])
            for n in (10,20,30,40,50,60):
                args=['--action','train','--allow-gpu']
                if n>10:args+=['--resume']
                if n<60:args+=['--stop-after-round',str(n)]
                child('train_to_'+str(n),args,expected=3 if n<60 else 0)
                child('audit_train_'+str(n),['--action','audit','--scope','train','--round',str(n)])
                child('test_'+str(n),['--action','test','--round',str(n),'--allow-gpu'])
                child('audit_test_'+str(n),['--action','test-audit','--round',str(n)])
                rows=[]
                for k in (10,20,30,40,50,60):
                    p=Path(configuration['test_output'])/f'round_{k:02d}/cpu_audit/completed/report.json'
                    if p.exists():rows.append(json.loads(p.read_text()))
                atomic(CTL/'results_so_far.json',rows)
            child('publish_report',['--action','report'])
            status('SUCCESS_60_ROUNDS_SIX_JOINT_TESTS',endpoint=60)
        except BaseException as exc:
            error=traceback.format_exc()
            with (CTL/'FAIL').open('x') as out:out.write(error)
            status('FAIL_STOPPED_NO_RETRY',error=repr(exc));raise
if __name__=='__main__':main()
