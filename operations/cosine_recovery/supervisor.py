"""复用修复后Smoke审计，从Joint Smoke继续；新身份、无重试。"""
from pathlib import Path
import os,json,time,subprocess,fcntl,traceback
from tbps.artifacts import ArtifactStore,checked,FileRef,sha_file,read_json
from tbps.alternating.contracts import require
PY='/home/lzf/ldx/envs/tbps-image/bin/python'
def run(root,old,manifest,ctl):
    ctl.mkdir(parents=True,exist_ok=True)
    with (ctl/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        meta=read_json(manifest)
        for p,h in meta['tool_sources'].items():checked(FileRef(p,h))
        checked(FileRef(**meta['frozen_configuration']))
        config=Path(meta['frozen_configuration']['path']);f=read_json(config)
        audit=Path(f['audits']['smoke']);ArtifactStore(audit,new_base=f['output_base']).verify('completed')
        proof=read_json(audit/'completed/report.json')
        require(proof['status']=='GH_TEMPORAL_COSINE_AUG_SMOKE_CPU_AUDIT_PASS'
            and proof['configuration_sha256']==sha_file(config)
            and proof['recovery_configuration_sha256']==sha_file(manifest),'matching independent corrected audit required')
        ident={'pid':os.getpid(),'ppid':os.getppid(),'pgid':os.getpgid(0),'sid':os.getsid(0),'tty':None,
            'time':time.time(),'recovery_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
            'frozen_configuration_sha256':sha_file(config),'recovery_configuration_sha256':sha_file(manifest)}
        with (ctl/'started.json').open('x') as h:json.dump(ident,h,indent=2)
        def status(phase,**extra):
            p=ctl/'status.pending';p.write_text(json.dumps({**ident,'phase':phase,'time':time.time(),**extra},indent=2));os.replace(p,ctl/'status.json')
            print(phase,extra,flush=True)
        env={**os.environ,'PYTHONPATH':str(old/'src'),'PYTHONDONTWRITEBYTECODE':'1',
            'MPLCONFIGDIR':str(ctl/'matplotlib'),'XDG_CACHE_HOME':str(ctl/'cache'),'CUDA_CACHE_PATH':str(ctl/'cuda_cache')}
        def child(label,args,expected=0,auditor=False):
            status(label)
            cmd=([PY,'-u','-B',str(root/'operations/gh_temporal_cosine_recovery.py'),'audit'] if auditor else
                [PY,'-u','-B',str(old/'operations/gh_temporal_cosine_aug5.py'),'--config',str(config)])+args
            with (ctl/(label+'.log')).open('x') as h:
                p=subprocess.Popen(cmd,cwd=old,env=env,stdin=subprocess.DEVNULL,stdout=h,stderr=subprocess.STDOUT)
                (ctl/'child.json').write_text(json.dumps({'pid':p.pid,'label':label,'time':time.time()}));rc=p.wait()
            (ctl/(label+'.exit')).write_text(str(rc)+'\n')
            require(rc==expected,f'{label} exit {rc}; failure preserved, no retry')
        try:
            child('03_joint_smoke',['--action','test-smoke','--round','1','--allow-gpu'])
            child('04_joint_smoke_audit',['--action','test-smoke-audit','--round','1'])
            for n in f['test_rounds']:
                args=['--action','train','--allow-gpu']
                if n>10:args+=['--resume']
                if n<60:args+=['--stop-after-round',str(n)]
                child('train_to_'+str(n),args,expected=3 if n<60 else 0)
                child('audit_train_'+str(n),['--scope','train','--round',str(n)],auditor=True)
                child('test_'+str(n),['--action','test','--round',str(n),'--allow-gpu'])
                child('audit_test_'+str(n),['--action','test-audit','--round',str(n)])
                rows=[]
                for k in f['test_rounds']:
                    p=Path(f['test_output'])/f'round_{k:02d}/cpu_audit/completed/report.json'
                    if p.exists():rows.append(read_json(p))
                (ctl/'results_so_far.json').write_text(json.dumps(rows,indent=2))
            child('report',['--action','report']);status('SUCCESS_60_ROUNDS_SIX_JOINT_TESTS')
        except BaseException:
            error=traceback.format_exc()
            with (ctl/'FAIL').open('x') as h:h.write(error)
            status('FAIL_STOPPED_NO_RETRY',error=error);raise
