"""Run candidates one at a time in isolated namespaces, selecting before hidden grading."""
import csv, json, re, subprocess, sys, functools
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent
TASKS=json.loads((HERE/'eval.json').read_text())
WORKER="""from __future__ import annotations
import sys,resource
resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3))
resource.setrlimit(resource.RLIMIT_CPU,(3,3))
resource.setrlimit(resource.RLIMIT_FSIZE,(262144,262144))
resource.setrlimit(resource.RLIMIT_NPROC,(4,4))
sys.path.insert(0,'/packages')
import math,numpy,random,json,pathlib,pytest
from types import SimpleNamespace
KEEP_MARGIN=EQUIVALENCE_MARGIN=0.03
eval_test=SimpleNamespace(IN_PROGRESS='in_progress')
code,checks=json.load(sys.stdin)
try:
    exec(code,globals())
    exec(checks,globals())
except BaseException:
    sys.exit(20)
print('completed')
"""
CMD=['bwrap','--die-with-parent','--new-session','--unshare-all','--clearenv',
     '--setenv','OPENBLAS_NUM_THREADS','1','--setenv','OMP_NUM_THREADS','1',
     '--ro-bind','/usr','/usr','--symlink','usr/lib64','/lib64','--symlink','usr/lib','/lib',
     '--ro-bind',sys.base_prefix,'/python','--ro-bind',sys.prefix+'/lib/python3.12/site-packages','/packages',
     '--proc','/proc','--dev','/dev','--size','16777216','--tmpfs','/tmp','--chdir','/tmp',
     '--','/python/bin/python3.12','-IB','-c',WORKER]

@functools.lru_cache(None)
def check(code,checks):
    try:
        p=subprocess.run(CMD,input=json.dumps([code,checks]),text=True,capture_output=True,timeout=8)
    except subprocess.TimeoutExpired:
        return False
    if p.returncode not in (0,20):
        raise RuntimeError(f'grader exited {p.returncode}: {p.stderr[-600:]}')
    return p.returncode==0 and p.stdout.strip().endswith('completed')

def audit(t):
    for entry in ('code','empty','wrong'):
        state=check(t[entry],t['hidden'])
        if state != (entry=='code'):
            raise ValueError((t['name'],entry,state))
    assert check(t['code'],'assert '+t['public'])
    return t['name']

def extract(reply):
    blocks=re.findall(r'^```(?:python|py)?[ \t]*\n(.*?)^```',reply,flags=re.M|re.S|re.I)
    return blocks[-1] if blocks else reply

def choose(task):
    index,answers=task
    public='assert '+TASKS[index]['public']
    codes=[extract(a['text']) for a in answers]
    return next((i for i,c in enumerate(codes) if check(c,public)),0)

def score(task):
    j,answers,chosen=task
    return [int(check(extract(answers[i]['text']),TASKS[j]['hidden'])) for i in (0,chosen)]

def run(path, pool):
    rows=json.loads(path.read_text())
    assert len(rows) in (2,4) and all(len(row['answers'])==len(TASKS) for row in rows)
    inputs=[(j,answers) for row in rows for j,answers in enumerate(row['answers'])]
    picks=list(pool.map(choose,inputs))
    (path.parent/'picks.json').write_text(json.dumps(picks))
    strategy = [(i,j) for j in range(3) for i in range(len(rows))]
    auto=[]
    for t,item in enumerate(TASKS):
        for cost,(i,j) in enumerate(strategy,1):
            ans=rows[i]['answers'][t][j]
            if check(extract(ans['text']),'assert '+item['public']):
                break
        else:
            i=j=0
        auto.append(dict(name=item['name'],row=i,answer=j,attempts=cost))
    (path.parent/'auto.json').write_text(json.dumps(auto,indent=1))
    for t,a in enumerate(auto):
        code=extract(rows[a['row']]['answers'][t][a['answer']]['text'])
        a['passed']=int(check(code,TASKS[t]['hidden']))
    (path.parent/'auto_scores.json').write_text(json.dumps(auto,indent=1))
    scores=iter(pool.map(score,[(j,answers,i) for (j,answers),i in zip(inputs,picks)]))
    for row in rows:
        cells=[next(scores) for _ in TASKS]
        yield dict(model=row['model'],training=row['variant'],context=row['context'],
                   greedy=sum(c[0] for c in cells),selected=sum(c[1] for c in cells),
                   seconds=round(row['seconds'],1),peak_mib=round(row["peak_mib"]) if row["peak_mib"] is not None else "",
                   at_limit=sum(a['at_limit'] for q in row['answers'] for a in q),
                   **{t['name']:str(v[0])+'/'+str(v[1]) for t,v in zip(TASKS,cells)})

if __name__ == '__main__':
    with ThreadPoolExecutor(5) as pool:
        print('Reference passed, empty and incorrect failed:',list(pool.map(audit,TASKS)),flush=True)
        if '--audit' not in sys.argv:
            results=[r for p in sorted(HERE.glob('*/predictions.json')) for r in run(p,pool)]
            if not results:
                sys.exit('no completed models')
            with (HERE/'results.csv').open('w') as out:
                writer=csv.DictWriter(out,fieldnames=results[0])
                writer.writeheader()
                writer.writerows(results)
