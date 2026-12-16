"""CPU tests for the benchmark. Use the Nacre repository as the current directory."""
from argparse import Namespace
from pathlib import Path
import json
import tempfile
from unittest.mock import patch

import tasks, grade, serve_bench

a,b=tasks.tasks()
assert len(a)==len(b)==8
assert not {i['name'] for i in a}.intersection({i['name'] for i in b})
assert b==grade.TASKS
for row in b:
    assert row['retrieved'] in {i['name'] for i in a}
    for kind in ('plain','rag'):
        assert row['code'] not in row[kind]
        assert row['hidden'] not in row[kind]

with tempfile.TemporaryDirectory() as tmp:
    base=Path(tmp)
    (base/'eval.json').write_text(json.dumps(b))
    requests=[]
    def fake(port,body):
        requests.append(body)
        task=b[((len(requests)-1)//3)%8]
        return dict(text=task['code'],tokens=30,at_limit=False)
    for adapter,label in [(None,'plain'),('trained','tuned')]:
        requests.clear()
        opts=Namespace(model='cached',adapter=adapter,tokens=384,label=label,port=8000,effort=None)
        with patch.object(serve_bench,'ROOT',base),patch.object(serve_bench,'request',fake):
            serve_bench.evaluate(opts)
        assert len(requests)==(96 if adapter else 48)
        assert all(x['messages'][0]['content'] in {r[k] for r in b for k in ('plain','rag')} for x in requests)
        with grade.ThreadPoolExecutor(5) as pool:
            rows=list(grade.run(base/label/'predictions.json',pool))
        assert len(rows)==(4 if adapter else 2)
        assert all(r['greedy']==r['selected']==8 for r in rows)
        assert all(v['attempts']==1 for v in json.loads((base/label/'auto.json').read_text()))
print('Split, prompt visibility, two/four-arm replay and score checks passed.')
