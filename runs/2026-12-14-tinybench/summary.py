"""Write a descriptive scorecard from saved outcomes. No model access required."""
import csv, json
from pathlib import Path

root=Path(__file__).resolve().parent
paths=[root/n for n in ('1b7','3b','4b')]
rows=list(csv.DictReader((root/'results.csv').read_text().splitlines()))
lines=['# Nacre small repository benchmark','',
       'Eight functions for training and eight later functions for scoring. Each number in the table is the count of held-out functions that passed. A single function changes the score by 12.5 percentage points.','',
       'Each pair shows **one greedy answer / one answer chosen from three** using a public example. Auto tries the four configurations in order until a public example passes. Its answers are scored separately on the hidden checks.','',
       '| Model | Base | Base + retrieval | Adapter | Adapter + retrieval | Auto |',
       '|---|---:|---:|---:|---:|---:|']
details=[]
costs=[]
for folder in paths:
    train=json.loads((folder/'training.json').read_text())
    name=train['model']
    group=[r for r in rows if r['model']==name]
    assert [(r['training'],r['context']) for r in group]==[('base','plain'),('base','rag'),('trained','plain'),('trained','rag')]
    auto=json.loads((folder/'auto_scores.json').read_text())
    assert len(auto)==8
    pairs=[r['greedy']+' / '+r['selected'] for r in group]
    scores=sum(x['passed'] for x in auto)
    lines.append('| '+' | '.join([name,*pairs,str(scores)])+' |')
    details+=['','### '+name,'','| Task | Base | Base + retrieval | Adapter | Adapter + retrieval | Auto |',
              '|---|---:|---:|---:|---:|---:|']
    for a in auto:
        k=a['name']
        details.append('| '+' | '.join([k,*[r[k] for r in group],str(a['passed'])])+' |')
    costs.append(f"| {name} | {train['train_seconds']:.1f} | {sum(float(r['seconds']) for r in group):.1f} | {max(int(r['peak_mib']) for r in group)} | {sum(int(r['at_limit']) for r in group)} / 96 |")
lines+=['','These are diagnostic results from a single seed. The public example is deliberately weak. For example, a 3B model returned only 1 or 2 for a temperature-selection problem, passing the visible example but failing the actual choice among 0.2, 0.6 and 1.0.','',
        '## Cost on one RTX 5070 Ti','',
        '| Model | Training loop (s) | Four generation batches (s) | Peak PyTorch evaluation allocation (MiB) | Replies at token limit |',
        '|---|---:|---:|---:|---:|',*costs,'',
        'Training and generation timings exclude model loading and grading. Inference ran in Transformers with 384 new tokens, one greedy answer and two samples per task. The generation time includes both decoding calls per configuration. Training used rank-16 QLoRA for two epochs. Retrieval supplied one training example. Adapters were generated separately per model.','',
        '## Per-function results','',
        'A 1 means the answer passed the adapted repository assertions. A 0 means it failed.',*details,'',
        '## Limits','',
        'One repository, manually selected tasks, eight training examples, eight evaluation tasks, and no independent training repeats. This cannot establish model superiority, estimate p95 deployment latency or validate a two-point quality floor. Qwen4, gpt-oss, Gemma and Inkling were not available locally. No conclusions about those models follow from this run. See README.md for the full method.']

lines += ['', '## Changes on the same eight functions','',
          'Both sides below use the same prompt, decoding rule and held-out tasks. Gained counts a base failure corrected by the adapter. Lost counts the reverse.','',
          '| Model | Context | Answer rule | Gained | Lost | Unchanged |',
          '|---|---|---|---:|---:|---:|']
for folder in paths:
    name=json.loads((folder/'training.json').read_text())['model']
    group=[r for r in rows if r['model']==name]
    tasks=[r['name'] for r in json.loads((folder/'auto_scores.json').read_text())]
    for i in [0,1]:
        for j,label in enumerate(['Greedy','Selected']):
            a=[int(group[i][task].split('/')[j]) for task in tasks]
            b=[int(group[i+2][task].split('/')[j]) for task in tasks]
            gain=sum(x<y for x,y in zip(a,b))
            lost=sum(x>y for x,y in zip(a,b))
            lines.append(f"| {name} | {['Plain','Retrieval'][i]} | {label} | {gain} | {lost} | {8-gain-lost} |")
(root/'summary.md').write_text('\n'.join(lines)+'\n')
