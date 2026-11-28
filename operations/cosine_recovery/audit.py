"""只读复用历史GPU产物；保留原来源/预算/数值审计，显式版本化摘要修复。"""
from pathlib import Path
import json,time
import torch
from tbps.artifacts import ArtifactStore,FileRef,checked,sha_file,json_bytes,read_json
from tbps.alternating.contracts import require
from tbps.temporal_cosine.sources import load
from .bridge import load_bridge
from .audit_math_v2 import audit_attraction

def run(manifest,scope,endpoint=None):
    import torchvision.transforms.functional
    require(not torch.cuda.is_initialized(),'independent CPU recovery audit')
    meta=read_json(manifest)
    for p,h in meta['tool_sources'].items():checked(FileRef(p,h))
    checked(FileRef(**meta['frozen_configuration']))
    checked(FileRef(**meta['original_failure']))
    path=meta['frozen_configuration']['path'];f,c=load(path,scope)
    endpoint=1 if scope=='smoke' else endpoint
    require(endpoint in ([1] if scope=='smoke' else f['test_rounds']),'predeclared endpoint')
    bridge=load_bridge(f,scope,endpoint)
    import tbps.temporal_cosine.audit as original
    import tbps.temporal_cosine.audit_math as original_math
    target=Path(f['audits'][scope]) if scope=='smoke' else Path(f['audits'][scope])/f'round_{endpoint:02d}'
    require(not (target/'completed').exists(),'new audit receipt only; old failure retained')
    native_math=original_math.audit_attraction;native_publish=ArtifactStore.publish
    refs=tuple(FileRef(p,h) for p,h in meta['tool_sources'].items())+(FileRef(str(manifest),sha_file(manifest)),)
    def corrected(log,*args,**kwargs):
        before,after=bridge.endpoints(log)
        return audit_attraction(log,*args,**kwargs,h_legacy_before=before,h_legacy_after=after)
    def publish(store,key,files,provenance,**kwargs):
        if store.root.resolve()==target.resolve() and key=='completed':
            result=__import__('json').loads(files['report.json'])
            result.update(H_hash_audit=bridge.finish(),audit_tool_version=meta['version'],
                recovery_configuration_sha256=sha_file(manifest),
                original_failed_supervisor=meta['original_failure'],
                frozen_training_source_configuration=meta['frozen_configuration'])
            files={**files,'report.json':json_bytes(result)}
            provenance={**provenance,'audit_tool_version':meta['version'],'recovery_configuration_sha256':sha_file(manifest)}
            kwargs['sources']=tuple(kwargs.get('sources',()))+refs
        return native_publish(store,key,files,provenance,**kwargs)
    original_math.audit_attraction=corrected;ArtifactStore.publish=publish
    try:original.audit(path,scope,endpoint)
    finally:original_math.audit_attraction=native_math;ArtifactStore.publish=native_publish
    return read_json(target/'completed/report.json')
