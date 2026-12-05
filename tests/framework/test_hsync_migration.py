"""迁移清单、防路径逃逸、分块路径读取及新服务器调度回归（纯CPU/无模型）。"""
from pathlib import Path
import contextlib,importlib.util,io,json,tempfile,unittest,hashlib
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
def load(name,file):
    spec=importlib.util.spec_from_file_location(name,ROOT/'operations'/file);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
migration=load('migration','hsync_migration.py');pipeline=load('pipeline','hsync_pipeline.py')
class MigrationChecks(unittest.TestCase):
    def test_stream_paths_and_escaped_strings(self):
        with tempfile.TemporaryDirectory(dir='/home/lzf/ldx/tmp') as d:
            p=Path(d)/'large.json';ref='/home/lzf/ldx/测试/file.json'
            value={'noise':'quotes " and slash \\','pad':'x'*(1024*1024-20),'path':ref,'other':'plain'}
            p.write_text(json.dumps(value));self.assertEqual(list(migration.large_json_paths(p)),[ref])
    def test_verify_and_tamper(self):
        with tempfile.TemporaryDirectory(dir='/home/lzf/ldx/tmp') as d:
            root=Path(d);file=root/'payload';file.write_text('stable')
            m=root/'manifest.json';m.write_text(json.dumps({'schema':'hsync-migration-manifest-1','files':[{'path':str(file),'size':file.stat().st_size,'sha256':migration.sha(file)}]}))
            with contextlib.redirect_stdout(io.StringIO()):migration.verify(m)
            file.write_text('changed')
            with contextlib.redirect_stdout(io.StringIO()),self.assertRaises(SystemExit):migration.verify(m)
    def test_unsafe_path_rejected(self):
        with tempfile.TemporaryDirectory(dir='/home/lzf/ldx/tmp') as d:
            p=Path(d)/'manifest.json';p.write_text(json.dumps({'schema':'hsync-migration-manifest-1','files':[{'path':'/home/lzf/ldx/../.ssh/key','size':0,'sha256':'0'*64}]}))
            with self.assertRaises(ValueError):migration.verify(p)
    def test_full_pipeline_plan(self):
        jobs=pipeline.plan();train=[x for x in jobs if x[0].startswith('train_')]
        self.assertEqual(len(jobs),34);self.assertEqual([x[0] for x in train],['train_10','train_20','train_30','train_40','train_50','train_60'])
        self.assertNotIn('--resume',train[0][1]);self.assertTrue(all('--resume' in x[1] for x in train[1:]));self.assertEqual([x[2] for x in train],[3,3,3,3,3,0])
    def test_fresh_cannot_overwrite_existing_attempt(self):
        with tempfile.TemporaryDirectory(dir='/home/lzf/ldx/tmp') as d:
            root=Path(d);(root/'train').mkdir();config=root/'config.json';config.write_text('{}')
            with patch.object(pipeline,'OUT',root),patch.object(pipeline,'CFG',config),patch.object(pipeline,'SHA',hashlib.sha256(config.read_bytes()).hexdigest()):
                with self.assertRaisesRegex(RuntimeError,'fresh destination consumed'):pipeline.run(str(root/'control'),'fresh')
if __name__=='__main__':unittest.main()
