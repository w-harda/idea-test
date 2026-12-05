"""续跑调度及NVML异常观测边界回归；不启动模型或CUDA。"""
from pathlib import Path
import importlib.util,subprocess,tempfile,unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
def load(name,file):
    spec=importlib.util.spec_from_file_location(name,ROOT/'operations'/file)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
observer=load('observer','gh_hsync_nvml_entry.py')
resume=load('resume','gh_hsync_resume60.py')
class Checks(unittest.TestCase):
    def test_nvml_specific_fallback(self):
        result=subprocess.CompletedProcess(['nvidia-smi'],18,'Failed to initialize NVML: Driver/library version mismatch\n','')
        with patch.object(observer.subprocess,'run',return_value=result):
            self.assertTrue(observer.nvml_query([]).startswith('NVML_UNAVAILABLE_DRIVER_LIBRARY_MISMATCH'))
        for code,error in [(1,'permission denied'),(18,'unrelated failure')]:
            with patch.object(observer.subprocess,'run',return_value=subprocess.CompletedProcess(['nvidia-smi'],code,error,'')):
                with self.assertRaises(subprocess.CalledProcessError):observer.nvml_query([])
    def test_native_ram_disk_inode_gates_retained(self):
        from tbps.alternating.configured_cli import resources
        for blocked in (None,'minimum_ram_bytes','minimum_disk_bytes','minimum_free_inodes'):
            limits={'minimum_ram_bytes':0,'minimum_disk_bytes':0,'minimum_free_inodes':0}
            if blocked:limits[blocked]=1<<70
            f={'resource_probe_directory':'/home/lzf/ldx/tmp','resources':{'train':limits}}
            with patch.object(subprocess,'check_output',return_value='observed'),patch.object(observer,'nvml_query',return_value='observed'):
                old=resources(f,'train');new=observer.observed_resources(f,'train')
            self.assertEqual(old['checks'],new['checks']);self.assertEqual(old['resource_eligible'],new['resource_eligible'])
            self.assertEqual(set(new['checks']),{'RAM','disk','inodes'})
    def test_resume_plan(self):
        stages=resume.plan();self.assertEqual(len(stages),25)
        training=[s for s in stages if s[0].startswith('train_to_')]
        self.assertEqual([int(s[0].split('_')[-1]) for s in training],[20,30,40,50,60])
        self.assertTrue(all('--resume' in s[1] for s in training));self.assertEqual([s[2] for s in training],[3,3,3,3,0])
    def test_evidence_change_rejected(self):
        with tempfile.TemporaryDirectory(dir='/home/lzf/ldx/tmp') as d:
            p=Path(d)/'evidence';p.write_text('old');snapshot={str(p):resume.sha_file(p)};resume.protect(snapshot)
            p.write_text('changed')
            with self.assertRaises(RuntimeError):resume.protect(snapshot)
if __name__=='__main__':unittest.main()
