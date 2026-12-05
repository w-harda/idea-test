"""独立资源观测兼容：仅NVML版本不匹配降级为明确不可用；数值源码和资源门禁保持。"""
from pathlib import Path
import os,resource,shutil,subprocess,sys
ROOT=Path('/home/lzf/ldx/projects/idea-test-tbps-gh-fixed-jvp-hsync-aug-v1-20261204')
sys.path.insert(0,str(ROOT/'src'))
from tbps.artifacts import sha_file


def nvml_query(args):
    p=subprocess.run(['nvidia-smi',*args],capture_output=True,text=True,timeout=20)
    if p.returncode==0:return p.stdout.strip()
    error=(p.stdout+' '+p.stderr).strip()
    if p.returncode==18 and 'Driver/library version mismatch' in error:
        return 'NVML_UNAVAILABLE_DRIVER_LIBRARY_MISMATCH: '+error.replace('\n',' ')
    raise subprocess.CalledProcessError(p.returncode,p.args,output=p.stdout,stderr=p.stderr)


def observed_resources(f,scope):
    """原configured_cli.resources的CPU/RAM/磁盘/inode计算逐式保留，无显存门槛。"""
    gpu=nvml_query(['--id=0','--query-gpu=name,memory.free,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'])
    processes=nvml_query(['--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader,nounits'])
    mem={x.split(':')[0]:int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines()}
    base=Path(f['resource_probe_directory']);disk=shutil.disk_usage(base);ino=os.statvfs(base)
    limits=f['resources'][scope]
    checks={'RAM':mem['MemAvailable']>=limits['minimum_ram_bytes'],'disk':disk.free>=limits['minimum_disk_bytes'],'inodes':ino.f_favail>=limits['minimum_free_inodes']}
    usage=resource.getrusage(resource.RUSAGE_SELF)
    return {'policy':'shared_observe_only_no_VRAM_floor','GPU':gpu,'compute_processes':processes,
        'available_RAM_bytes':mem['MemAvailable'],'free_disk_bytes':disk.free,'free_inodes':ino.f_favail,
        'CPU_user_seconds':usage.ru_utime,'CPU_system_seconds':usage.ru_stime,'peak_RSS_bytes':usage.ru_maxrss*1024,
        'checks':checks,'resource_eligible':all(checks.values()),
        'GPU_observation_status':'NVML_UNAVAILABLE' if gpu.startswith('NVML_UNAVAILABLE') else 'AVAILABLE',
        'resource_observer_version':'hsync-nvml-observer-1','observer_sha256':sha_file(__file__)}


def main():
    import tbps.alternating.configured_cli as cli
    cli.resources=observed_resources
    # 原入口在此后导入；训练/评测所用资源函数均明确绑定此独立观测版本。
    from tbps.fixed_jvp_hsync_aug.run import main as original_main
    original_main()
if __name__=='__main__':main()
