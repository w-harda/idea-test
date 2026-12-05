"""固定HSync版本的只读资产清点、逐文件迁移校验；不导入模型或启动实验。"""
from pathlib import Path
from collections import deque,Counter
import argparse,hashlib,json,os,re,time
SCIENCE=Path('/home/lzf/ldx/projects/idea-test-tbps-gh-fixed-jvp-hsync-aug-v1-20261204')
CONFIG=SCIENCE/'configs/framework/gh_fixed_jvp_hsync_aug_v1_attempt2.server.json'
CONFIG_SHA='658bca44f9a1f10fda5ab0aa28e5b30ba9dc146694c74bc64c205a33b09da6c4'
ROOT=Path(__file__).resolve().parents[1]
ALLOWED=('/home/lzf/ldx/','/home/lzf/TBPS/','/home/lzf/Attack/')

def sha(path):
    path=Path(path);before=path.stat();h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    after=path.stat()
    if (before.st_ino,before.st_size,before.st_mtime_ns)!=(after.st_ino,after.st_size,after.st_mtime_ns):raise RuntimeError('file changed during hashing: '+str(path))
    return h.hexdigest()

def category(path):
    p=str(path)
    if '/TBPS/Datasets/' in p:return 'dataset'
    if '/conditions_full/' in p:return 'fixed_attribute_cache'
    if '/gallery_train/' in p:return 'clean_train_gallery'
    if '/qualification/' in p:return 'text_qualification'
    if '/envs/' in p:return 'report_environment'
    if path.suffix in ('.py','.yaml','.yml','.toml','.sh') or path.name.upper().startswith(('LICENSE','README')):return 'code_config'
    if path.suffix in ('.pt','.pth','.bin','.gz'):return 'weights_tensors'
    return 'metadata_provenance'

def large_json_paths(path):
    # 迁移清点只提取路径；原JSON字节/审计语义保持，不建立大型JSON对象。
    token=re.compile(r'"(?:[^"\\]|\\.)*"')
    with path.open('r',encoding='utf-8') as stream:
        buf=''
        while True:
            chunk=stream.read(1024*1024);buf+=chunk;pos=0
            while True:
                start=buf.find('"',pos)
                if start<0:buf='';break
                match=token.match(buf,start)
                if match is None:
                    buf=buf[start:]
                    if len(buf)>8*1024*1024:raise RuntimeError('oversized JSON string during path inventory')
                    break
                raw=match.group(0)
                if raw.startswith('"/home/lzf/'):
                    yield json.loads(raw)
                pos=match.end()
            if not chunk:
                if buf.strip():raise ValueError('unfinished JSON string')
                break


def inventory(destination,trace=None):
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
    if sha(CONFIG)!=CONFIG_SHA:raise RuntimeError('fixed configuration changed')
    f=json.loads(CONFIG.read_text());files={};directories=set();missing=set();queue=deque();scanned=set()
    def add(value,origin):
        if not isinstance(value,str) or not value.startswith(ALLOWED):return
        if '/.ssh/' in value or '/.git/' in value or '/envs/' in value or '/__pycache__/' in value or value.endswith('.pyc'):return
        p=Path(value)
        if p.is_file():
            if value not in files:files[value]={'path':value,'category':category(p),'origin':origin};queue.append(p)
        elif p.is_dir():directories.add(value)
        else:missing.add(value)
    def walk(v,origin):
        if isinstance(v,dict):
            for k,x in v.items():add(k,origin);walk(x,origin)
        elif isinstance(v,list):
            for x in v:walk(x,origin)
        elif isinstance(v,str):add(v,origin)
    expand={str(CONFIG)}
    for key in ('G_manifest','clean_completed','dataset_config','augmentation_upstreams','baseline_reference'):
        expand.add(f['fixed_resources'][key]['path'])
    if trace:
        for value in json.loads(Path(trace).read_text())['files']:add(value,'observed CPU preflight read')
    add(str(CONFIG),'fixed_config')
    # 全部原始图像，且保持官方Train/Test划分文件原样。
    dataset=Path(f['native_template']['prototype']['image_root'])
    for p in dataset.rglob('*'):
        if p.is_file():add(str(p),'CUHK-PEDES full images')
    # 新代码依赖通过Git bundle保存；这些静态入口是旧源码精确身份的一部分。
    for base in (SCIENCE,Path('/home/lzf/ldx/projects/idea-test-tbps-gh-hsync-resume60-20261205')):
        for p in (base/'operations').glob('*.py'):add(str(p),'operation entries')
    for p in [SCIENCE/'AGENTS.md',SCIENCE/'pyproject.toml',SCIENCE/'README.md',SCIENCE/'configs/framework/gh_fixed_jvp_hsync_aug_v1.baseline.json']:
        add(str(p),'project metadata')
    for base in [Path('/home/lzf/Attack/IRRA-main/IRRA-main'),Path('/home/lzf/ldx/projects/idea-TBPS-test1-github-sync-20261014'),Path('/home/lzf/ldx/projects/idea-TBPS-test1')]:
        for pattern in ('LICENSE*','README*'):
            for p in base.glob(pattern):add(str(p),'upstream documentation')
    for base in [SCIENCE,Path('/home/lzf/ldx/projects/idea-TBPS-test1-github-sync-20261014'),Path('/home/lzf/ldx/projects/idea-TBPS-test1')]:
        for p in (base/'ontology').rglob('*'):
            if p.is_file():add(str(p),'caption ontology and aliases')
    for p in (Path(f['native_template']['prototype']['history_root'])/'qualification').rglob('*'):
        if p.is_file():add(str(p),'qualification inputs')
    while queue:
        p=queue.popleft()
        if p.suffix!='.json' or p in scanned:continue
        if str(p) not in expand and p.name!='manifest.json':continue
        scanned.add(p)
        if p.stat().st_size>64*1024*1024:
            for value in large_json_paths(p):add(value,str(p))
            continue
        try:
            value=json.loads(p.read_text());walk(value,str(p))
            if p.name=='manifest.json' and isinstance(value,dict):
                for relative in value.get('files_sha256',{}):add(str(p.parent/relative),str(p))
        except (UnicodeError,json.JSONDecodeError) as e:raise RuntimeError('invalid dependency JSON: '+str(p)) from e
    # 独立检查当前配置直接锁定的来源；历史JSON的所有字段并不都是运行时依赖。
    for section in ('producers','runtime_pins','tools'):
        for p,h in f[section].items():
            if sha(p)!=h:raise RuntimeError('active source mismatch: '+p)
    for ref in f['fixed_resources'].values():
        if sha(ref['path'])!=ref['sha256']:raise RuntimeError('active resource mismatch: '+ref['path'])
    groups=Counter();counts=Counter()
    ordered=[]
    for i,path in enumerate(sorted(files),1):
        item=files[path];p=Path(path);item.update(size=p.stat().st_size,sha256=sha(p));ordered.append(item)
        groups[item['category']]+=item['size'];counts[item['category']]+=1
        if i%5000==0:print('HASH_PROGRESS',i,len(files),flush=True)
    summary={'schema':'hsync-migration-manifest-1','method':'GH-FixedJVP-HSync-Aug-v1','config':{'path':str(CONFIG),'sha256':CONFIG_SHA},'files':ordered,'directories':sorted(directories),'file_count':len(ordered),'total_bytes':sum(x['size'] for x in ordered),'groups':{k:{'files':counts[k],'bytes':groups[k]} for k in sorted(groups)},'not_existing_references':sorted(missing),'note':'Required runtime assets: active source pins, explicit cache/dataset/model manifests and observed CPU preflight reads. Cached upstream provenance JSON is copied byte-for-byte but unrelated historical experiments are not recursively expanded. Report-only environments are exported separately; no active HSync training output is copied.'}
    (destination/'ASSET_MANIFEST.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    (destination/'rsync-files.txt').write_text(''.join(x['path'].lstrip('/')+'\n' for x in ordered))
    (destination/'ASSET_SUMMARY.json').write_text(json.dumps({k:v for k,v in summary.items() if k not in ('files','directories','not_existing_references')},ensure_ascii=False,indent=2))
    print('INVENTORY_COMPLETE',json.dumps(summary['groups']),summary['total_bytes'],len(missing),flush=True)

def verify(manifest,prefix='/',max_errors=20):
    manifest=Path(manifest);d=json.loads(manifest.read_text());errors=[];checked=0
    if d.get('schema')!='hsync-migration-manifest-1':raise ValueError('manifest schema')
    seen=set()
    for item in d['files']:
        raw=item['path'];p=Path(raw)
        if not raw.startswith(ALLOWED) or '..' in p.parts or raw in seen:raise ValueError('unsafe/duplicate manifest path')
        seen.add(raw);target=Path(prefix)/raw.lstrip('/')
        try:
            if target.stat().st_size!=item['size'] or sha(target)!=item['sha256']:raise ValueError('size/SHA mismatch')
        except (OSError,ValueError) as e:
            errors.append({'path':raw,'error':str(e)})
            if len(errors)>=max_errors:break
        checked+=1
    print(json.dumps({'status':'PASS' if not errors and checked==len(d['files']) else 'FAIL','checked':checked,'expected':len(d['files']),'errors':errors},ensure_ascii=False,indent=2))
    if errors or checked!=len(d['files']):raise SystemExit(1)

def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest='action',required=True)
    p=sub.add_parser('inventory');p.add_argument('--output',required=True);p.add_argument('--trace')
    p=sub.add_parser('verify');p.add_argument('--manifest',required=True);p.add_argument('--prefix',default='/')
    a=ap.parse_args()
    if a.action=='inventory':inventory(a.output,a.trace)
    else:verify(a.manifest,a.prefix)
if __name__=='__main__':main()
