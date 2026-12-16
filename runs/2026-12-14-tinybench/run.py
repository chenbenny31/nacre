"""Run locally cached models in separate processes. No downloads or engine installs."""
import gc, json, os, sys, time
from pathlib import Path
import subprocess

os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",TOKENIZERS_PARALLELISM="false")
ROOT=Path(__file__).resolve().parent
MODELS={"3b":("Qwen2.5-Coder-3B-Instruct","488639f1ff808d1d3d0ba301aef8c11461451ec5"),
        "4b":("Qwen3-4B-Instruct-2507","cdbee75f17c01a7cc42f958dc650907174af0554"),
        "1b7":("Qwen3-1.7B","70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")}
if len(sys.argv)==1:
    for key in MODELS:
        if not (ROOT/key/"predictions.json").exists():
            subprocess.run([sys.executable,__file__,key],check=True)
    sys.exit()

import torch, yaml
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM
sys.path.insert(0,os.getcwd())
from nacre.distill.train import train, IGNORED
key=sys.argv[1]
name,revision=MODELS[key]
out=ROOT/key
out.mkdir(exist_ok=True)
start=time.monotonic()
config=yaml.safe_load(Path('configs/pilot.yaml').read_text())
config["model"]={"repo":"Qwen/"+name,"revision":revision}
config['training'].update(gradient_accumulation=2,epochs=2,seed=42)
tok=AutoTokenizer.from_pretrained(config['model']['repo'], revision=revision, local_files_only=True,padding_side='left')
def render(prompt):
    return tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
examples=[]
for row in (ROOT/"train.jsonl").read_text().splitlines():
    q,a=json.loads(row)['messages']
    p=tok.encode(render(q['content']),add_special_tokens=False)
    y=tok.encode(a['content']+tok.eos_token,add_special_tokens=False)
    assert len(p+y)<=2048
    examples.append((p+y,[IGNORED]*len(p)+y))
assert len(examples)==8
if not (out/'training.json').exists():
    print('Training',name,flush=True)
    record=train(config,examples,out/'adapter',out/'steps.jsonl')
    (out/'training.json').write_text(json.dumps(record|{'config':config['training'],'model':name,'revision':revision},indent=2))
    gc.collect()
    torch.cuda.empty_cache()
print('Evaluating',name,flush=True)
base=AutoModelForCausalLM.from_pretrained(config['model']['repo'], revision=revision, local_files_only=True,
    dtype=torch.bfloat16,device_map={"":0},attn_implementation='sdpa')
model=PeftModel.from_pretrained(base,str(out/'adapter')).eval()
tasks=json.loads((ROOT/'eval.json').read_text())
rows=[]
@torch.inference_mode()
def predict(variant):
    for context in ('plain','rag'):
        prompts=[render(t[context]) for t in tasks]
        batch=tok(prompts,return_tensors='pt',padding=True,add_special_tokens=False).to('cuda')
        w=batch.input_ids.shape[1]
        assert w+384<=2048
        answers=[[] for t in tasks]
        torch.cuda.reset_peak_memory_stats()
        t0=time.monotonic()
        for k in (1,2):
            torch.manual_seed(43+k)
            choices=model.generate(**batch,max_new_tokens=384,use_cache=True,do_sample=k>1,num_return_sequences=k,
                pad_token_id=tok.pad_token_id,**(dict(temperature=0.6,top_p=0.95,top_k=0) if k>1 else {}))
            outputs=choices[:,w:].tolist()
            for i,ids in enumerate(outputs):
                n=ids.index(tok.eos_token_id)+1 if tok.eos_token_id in ids else len(ids)
                answers[i//k].append(dict(text=tok.decode(ids,skip_special_tokens=True),tokens=n,at_limit=n==384))
        sec=time.monotonic()-t0
        rows.append(dict(model=name,variant=variant,context=context,seconds=sec,peak_mib=torch.cuda.max_memory_allocated()/2**20,answers=answers))
        print(name,variant,context,round(sec,2),flush=True)
with model.disable_adapter():
    predict('base')
predict('trained')
(out/'predictions.json').write_text(json.dumps(rows,indent=1))
print('Finished',name,round(time.monotonic()-start,1),flush=True)
