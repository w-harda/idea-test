"""从已审计R10边界续跑到R60；只调用原冻结训练/审计/评测入口。"""
from pathlib import Path
import argparse, fcntl, hashlib, json, os, subprocess, sys, time

ROOT = Path('/home/lzf/ldx/projects/idea-test-tbps-gh-fixed-jvp-hsync-aug-v1-20261204')
PY = '/home/lzf/ldx/envs/tbps-image/bin/python'
CFG = ROOT / 'configs/framework/gh_fixed_jvp_hsync_aug_v1_attempt2.server.json'
OUT = Path('/home/lzf/ldx/outputs/tbps-framework-gh-fixed-jvp-hsync-aug-v1-attempt2-20261204')
CTL = Path('/home/lzf/ldx/tmp/gh_fixed_jvp_hsync_aug_v1_attempt2_resume60_20261205')
OLD = Path('/home/lzf/ldx/tmp/gh_fixed_jvp_hsync_aug_v1_attempt2_r10_20261204')
ENTRY = Path(__file__).resolve().with_name('gh_hsync_nvml_entry.py')
CONFIG_SHA = '658bca44f9a1f10fda5ab0aa28e5b30ba9dc146694c74bc64c205a33b09da6c4'
sys.path.insert(0, str(ROOT / 'src'))
from tbps.artifacts import ArtifactStore, read_json, sha_file


def plan():
    stages = []
    for n in (20, 30, 40, 50, 60):
        args = ['--action', 'train', '--allow-gpu', '--resume']
        if n < 60:
            args += ['--stop-after-round', str(n)]
        stages += [
            (f'train_to_{n}', args, 3 if n < 60 else 0),
            (f'audit_train_{n}', ['--action','audit','--scope','train','--round',str(n)], 0),
            (f'test_{n}', ['--action','test','--round',str(n),'--allow-gpu'], 0),
            (f'audit_test_{n}', ['--action','test-audit','--round',str(n)], 0),
            (f'compare_{n}', ['--action','report','--round',str(n)], 0),
        ]
    return stages


def verify_start():
    if sha_file(CFG) != CONFIG_SHA:
        raise RuntimeError('configuration SHA mismatch')
    f = read_json(CFG)
    for path, expected in f['tools'].items():
        if sha_file(path) != expected:
            raise RuntimeError('frozen tool SHA mismatch: ' + path)
    if read_json(OLD / 'status.json')['phase'] != 'SUCCESS_ROUND_10_ONLY_STOPPED':
        raise RuntimeError('R10 supervisor did not complete')
    if read_json(OUT / 'train/boundaries/latest.json')['round'] != 10:
        raise RuntimeError('exact R10 resume boundary required')
    for directory in (OUT/'train',OUT/'smoke',OUT/'test/smoke',OUT/'test/round_10'):
        if list(directory.glob('FAIL*')):
            raise RuntimeError('existing FAIL marker; no retry')
    for n in (20,30,40,50,60):
        if (OUT/f'test/round_{n:02d}').exists() or (OUT/f'train/checkpoints/round_{n:02d}').exists():
            raise RuntimeError('future endpoint already exists; inspect before launching')
    checks = [
        (OUT/'smoke_cpu_audit','completed','GH_FIXED_JVP_HSYNC_AUG_SMOKE_CPU_AUDIT_PASS'),
        (OUT/'train_cpu_audit/round_10','completed','GH_FIXED_JVP_HSYNC_AUG_TRAIN_CPU_AUDIT_PASS'),
        (OUT/'test/round_10/cpu_audit','completed','GH_FIXED_JVP_HSYNC_AUG_JOINT_TEST_CPU_AUDIT_PASS'),
    ]
    for folder, key, expected in checks:
        ArtifactStore(folder,new_base=OUT).verify(key)
        report = read_json(folder/key/'report.json')
        if report['status'] != expected or report['configuration_sha256'] != CONFIG_SHA:
            raise RuntimeError('matching audit PASS required: '+str(folder))
    ArtifactStore(OUT/'train/checkpoints',new_base=OUT).verify('round_10')
    ArtifactStore(OUT/'train/boundaries',new_base=OUT).verify('round_0010')
    paths = [CFG,ENTRY]
    paths += [p for p in OLD.iterdir() if p.is_file()]
    paths += [p for p in (OUT/'train/checkpoints/round_10').iterdir() if p.is_file()]
    paths += [p for p in (OUT/'test/round_10/cpu_audit/completed').iterdir() if p.is_file()]
    return {str(p):sha_file(p) for p in paths}


def protect(snapshot):
    for p, expected in snapshot.items():
        if sha_file(p) != expected:
            raise RuntimeError('protected R10 evidence changed: '+p)


def atomic(path, value):
    tmp = path.with_suffix('.pending')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2))
    os.replace(tmp,path)


def results():
    rows=[]
    for n in (10,20,30,40,50,60):
        p=OUT/f'test/round_{n:02d}/cpu_audit/completed'
        if p.exists():
            ArtifactStore(p.parent,new_base=OUT).verify('completed')
            d=read_json(p/'report.json')
            if d['status'] != 'GH_FIXED_JVP_HSYNC_AUG_JOINT_TEST_CPU_AUDIT_PASS' or d['configuration_sha256'] != CONFIG_SHA:
                raise RuntimeError('invalid audited result')
            rows.append(d)
    return rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--launch',action='store_true')
    ap.add_argument('--status',action='store_true')
    ap.add_argument('--dry-run',action='store_true')
    a=ap.parse_args()
    if a.status:
        for title,path in [('supervisor',CTL/'status.json'),('training',Path('/home/lzf/ldx/tmp/gh_fixed_jvp_hsync_aug_v1_attempt2_train_20261204/status.json')),('results',CTL/'results_so_far.json')]:
            print(title)
            print(path.read_text() if path.exists() else 'NOT_STARTED')
        return
    if not (a.launch or a.dry_run):
        ap.error('--launch, --dry-run or --status required')
    if a.dry_run:
        snapshot=verify_start()
        print(json.dumps({'status':'R10_CONTINUATION_PREFLIGHT_PASS','configuration_sha256':CONFIG_SHA,'protected_files':len(snapshot),'plan':plan()},ensure_ascii=False,indent=2))
        return
    CTL.mkdir(exist_ok=False)
    with (CTL/'supervisor.lock').open('x') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        env={**os.environ,'PYTHONPATH':str(ROOT/'src'),'PYTHONDONTWRITEBYTECODE':'1','MPLCONFIGDIR':str(CTL/'matplotlib'),'XDG_CACHE_HOME':str(CTL/'cache'),'CUDA_CACHE_PATH':str(CTL/'cuda_cache')}
        def status(phase,**extra):
            atomic(CTL/'status.json',{'phase':phase,'time':time.time(),'resume_from_round':10,'target_round':60,**extra})
        status('VERIFY_R10_CONTINUATION')
        try:
            snapshot=verify_start()
            cuda_probe = subprocess.run([PY,'-B','-c',"import torch,json; x=torch.arange(8,device='cuda',dtype=torch.float32); y=(x*x).sum(); torch.cuda.synchronize(); assert float(y.cpu())==140; print(json.dumps({'CUDA_available':True,'GPU':torch.cuda.get_device_name(0),'sum_squares':float(y.cpu()),'free_total':torch.cuda.mem_get_info()}))"],capture_output=True,text=True,check=True)
            atomic(CTL/'CUDA_PROBE.json',{'stdout':cuda_probe.stdout,'stderr':cuda_probe.stderr,'resources_entry_sha256':sha_file(ENTRY),'frozen_config_sha256':CONFIG_SHA,'scope':'resource observation only; scientific sources unchanged'})
            atomic(CTL/'protected_r10_sha256.json',snapshot)
            atomic(CTL/'started.json',{'pid':os.getpid(),'ppid':os.getppid(),'pgid':os.getpgid(0),'sid':os.getsid(0),'tty':None,'configuration_sha256':CONFIG_SHA,'execution_root':str(ROOT),'execution_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'launcher_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(__file__).resolve().parents[1],text=True).strip(),'launcher_sha256':sha_file(__file__),'resource_entry_sha256':sha_file(ENTRY),'resource_compatibility':'NVML mismatch only; original resource gates; CUDA probe PASS','resume_from_round':10,'target_round':60,'new_training_attempt':False,'time':time.time()})
            atomic(CTL/'results_so_far.json',results())
            for label,args,expected in plan():
                protect(snapshot)
                status(label)
                with (CTL/(label+'.log')).open('x') as log:
                    child=subprocess.Popen([PY,'-u','-B',str(ENTRY),'--config',str(CFG),*args],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                    atomic(CTL/'child.json',{'pid':child.pid,'label':label,'time':time.time()})
                    rc=child.wait()
                (CTL/(label+'.exit')).write_text(str(rc)+'\n')
                if rc != expected:
                    raise RuntimeError(f'{label} exit {rc}, expected {expected}; no automatic retry')
                if label.startswith('compare_'):
                    atomic(CTL/'results_so_far.json',results())
            protect(snapshot)
            if len(results()) != 6:
                raise RuntimeError('six independently audited Full results required')
            status('SUCCESS_60_ROUNDS_SIX_JOINT_TESTS_COMPARED',endpoint=60)
        except BaseException as exc:
            status('FAIL_STOPPED_NO_RETRY',error=repr(exc))
            raise


if __name__ == '__main__':
    main()
