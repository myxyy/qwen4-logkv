import copy
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen4MoeConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel

from test_qwen_training import tiny_config, Tokenizer
from qwen4_logkv.settings import Settings
from qwen4_logkv.weights import PREFIX, WeightReader
from qwen4_logkv.teacher_cache import build_cache
from qwen4_logkv.grouped_teacher_cache import build_grouped_cache
from qwen4_logkv.training_runtime import _hash
from qwen4_logkv.train import FeatureDataset


@pytest.fixture
def setup(tmp_path, monkeypatch):
    torch.manual_seed(11)
    s = Settings({k:tmp_path/k for k in ('MODEL_DIR','DATASET_DIR')},'test/tiny','a'*40)
    s.prepare_storage(); s.model_path.mkdir(parents=True)
    c=tiny_config(); c.num_hidden_layers=8
    c.layer_types=(['linear_attention']*3+['indexed_attention'])*2
    Qwen4MoeConfig(text_config=c.to_dict()).save_pretrained(s.model_path)
    teacher=Qwen4MoeTextModel(c).eval()
    tensors={}
    for k,v in teacher.state_dict().items():
        if k.endswith('ngram_embedding.weight'):
            for i,part in enumerate(v.chunk(3)):
                tensors[PREFIX+k[:-7]+f'.shard_{i}.weight']=part.contiguous()
        else:
            tensors[PREFIX+k]=v.contiguous()
    save_file(tensors,s.model_path/'model.safetensors')
    (s.model_path/'model.safetensors.index.json').write_text(json.dumps({
        'weight_map':{k:'model.safetensors' for k in tensors}}))
    source=tmp_path/'source.jsonl'
    source.write_text('\n'.join(json.dumps({'text':t}) for t in ['2 3 4','5 6 7 8 9','2 3 4']))
    monkeypatch.setattr('transformers.AutoTokenizer.from_pretrained',lambda *a,**kw:Tokenizer())
    args=SimpleNamespace(input=source,output=s.paths['DATASET_DIR']/'multi',layers=[3,7],
        layer_group_size=4,resume_boundary=None,device='cpu',precision='bf16',
        max_length=32,max_samples=None,validation_fraction=.5,reasoning_effort='high')
    return s,args


def compare(a,b):
    am=json.loads((a/'manifest.json').read_text());bm=json.loads((b/'manifest.json').read_text())
    assert am['layer']==bm['layer']
    assert am['rejected']==bm['rejected']=={'duplicate':1}
    for x,y in zip(am['records'],bm['records'],strict=True):
        assert {k:v for k,v in x.items() if k!='sha256'}=={k:v for k,v in y.items() if k!='sha256'}
        xx=torch.load(a/x['path'],weights_only=True);yy=torch.load(b/y['path'],weights_only=True)
        for k in xx:
            torch.testing.assert_close(xx[k],yy[k],rtol=0,atol=0)


def test_grouped_matches_legacy_and_training_format(setup):
    s,a=setup
    result=build_grouped_cache(s,a)
    assert result['layers']==[3,7]
    assert not (a.output/'incomplete.json').exists()
    assert [p.name for p in (a.output/'boundaries').iterdir()]==['after-0007']
    for layer in [3,7]:
        old=copy.copy(a);old.layer=layer;old.output=a.output.parent/f'legacy{layer}'
        build_cache(s,old)
        compare(old.output,a.output/f'layer-{layer:04d}')
        FeatureDataset(a.output/f'layer-{layer:04d}',s)
    with pytest.raises(FileExistsError):
        build_grouped_cache(s,a)


def test_resume_new_output_matches_and_preserves_source(setup):
    s,a=setup
    build_grouped_cache(s,a)
    first=copy.copy(a);first.layers=[3];first.output=a.output.parent/'first'
    build_grouped_cache(s,first)
    boundary=first.output/'boundaries/after-0003'
    before={p.name:_hash(p) for p in boundary.iterdir()}
    resume=copy.copy(a);resume.layers=[7];resume.output=a.output.parent/'resumed'
    resume.resume_boundary=boundary;resume.layer_group_size=2
    build_grouped_cache(s,resume)
    compare(a.output/'layer-0007',resume.output/'layer-0007')
    assert before=={p.name:_hash(p) for p in boundary.iterdir()}


@pytest.mark.parametrize('damage',['state','manifest','incomplete','source','dtype','rewind','shape','nonfinite','token'])
def test_resume_rejects_invalid_boundary(setup,damage):
    s,a=setup;a.layers=[3];build_grouped_cache(s,a)
    boundary=a.output/'boundaries/after-0003'
    a.resume_boundary=boundary;a.output=a.output.parent/'resume';a.layers=[7]
    if damage=='state':
        with (boundary/'00000000.pt').open('ab') as f:f.write(b'bad')
    elif damage=='manifest':
        with (boundary/'manifest.json').open('a') as f:f.write(' ')
    elif damage=='incomplete':(boundary/'incomplete.json').write_text('{}')
    elif damage=='source':
        with a.input.open('a') as f:f.write('\n')
    elif damage=='dtype':
        # A saved signature is hash-protected, even when a manifest is re-signed.
        m=json.loads((boundary/'manifest.json').read_text());m['signature']['dtype']='torch.bfloat16'
        (boundary/'manifest.json').write_text(json.dumps(m))
        (boundary/'complete.json').write_text(json.dumps({'manifest_sha256':_hash(boundary/'manifest.json')}))
    elif damage=='rewind':a.layers=[3]
    elif damage in ('shape','nonfinite','token'):
        path=boundary/'00000000.pt'
        state=torch.load(path,weights_only=True)
        if damage=='shape':state['hidden']=state['hidden'][...,:1]
        elif damage=='nonfinite':state['hidden'][0,0,0]=float('nan')
        else:state['input_ids'][0,0]+=1
        torch.save(state,path)
        m=json.loads((boundary/'manifest.json').read_text())
        m['records'][0]['state_sha256']=_hash(path)
        (boundary/'manifest.json').write_text(json.dumps(m))
        (boundary/'complete.json').write_text(json.dumps({'manifest_sha256':_hash(boundary/'manifest.json')}))
    with pytest.raises(ValueError):build_grouped_cache(s,a)


def test_failure_keeps_last_complete_boundary(setup,monkeypatch):
    s,a=setup
    original=WeightReader.decoder
    def fail(self,idx,**kw):
        if idx==4:raise RuntimeError('simulated failure')
        return original(self,idx,**kw)
    monkeypatch.setattr(WeightReader,'decoder',fail)
    with pytest.raises(RuntimeError,match='simulated'):build_grouped_cache(s,a)
    assert (a.output/'incomplete.json').exists()
    assert not (a.output/'layer-0003/incomplete.json').exists()
    assert (a.output/'layer-0007/incomplete.json').exists()
    boundary=a.output/'boundaries/after-0003'
    monkeypatch.setattr(WeightReader,'decoder',original)
    a.resume_boundary=boundary;a.output=a.output.parent/'recovery';a.layers=[7]
    build_grouped_cache(s,a)
    assert (a.output/'complete.json').exists()
    assert boundary.exists()
