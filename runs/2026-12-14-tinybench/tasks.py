"""Hand-picked Python function repair tasks from Nacre. Build from two immutable trees."""
import ast
import json
import pathlib
import re
import subprocess
from pathlib import Path

EARLY, LATE = "0a24008", "e48794a"

def source(commit, path):
    return subprocess.check_output(["git","show",commit+":"+path],text=True)

def get_function(text, name):
    item = next(x for x in ast.parse(text).body if isinstance(x,ast.FunctionDef) and x.name == name)
    return ast.get_source_segment(text,item)

# The first half is the entire retrieval and supervised training pool.
train = [
("gen","request_seed","Use SEED_STRIDE to allocate one block per run, offset by problem_index."),
("extract","extract_code","Return text between the last two lines containing FENCE, or None when fewer than two exist."),
("extract","code_hash","Hash Python after normalizing with ast.parse and ast.unparse, or its literal text if parsing fails. Return SHA256 hex."),
("cost","metric_values","Parse Prometheus metrics with _SAMPLE_LINE and _LABEL and sum numeric values by (metric name, le label or None). Skip comments."),
("cost","cache_config","Return the first vllm:cache_config_info metric mapped to CACHE_CONFIG_LABELS, filling absent values with None. Use _LABEL. Return {} if missing."),
("cost","quantile","Interpolate a quantile of cumulative Prometheus histogram counts. Treat infinity as the previous bound and empty distributions as None."),
("select","select","Choose the first candidate passing every public test or else the one passing most, ties by lowest index. Skip None. Return Selection(index, branch) with all_pass, most_pass, or none with index zero if all None."),
("distill/train","learning_rate","Linearly warm up from peak/warmup_steps to peak, then cosine decay toward zero by total_steps."),
]

# Public examples are written independently of the repository tests. Wrong answers
# exercise real failure cases in those tests. They never enter the model input.
test = [
("eval_dev_summary","keeps","Keep the distilled model if its pass rate trails the base by at most KEEP_MARGIN (0.03 inclusive).","keeps(0.6, 0.61) is True","distilled_rate > base_rate - KEEP_MARGIN","eval_dev","test_the_distilled_model_stays_unless_it_is_more_than_the_margin_below"),
("eval_dev_summary","choose_temperature","Given two mappings with identical keys, pick the temperature with the highest mean of both scores. Break ties using the smaller temperature.","choose_temperature({1:0, 2:1}, {1:1, 2:0}) == 1","max(base, key=base.get)","eval_dev","test_t8_is_the_best_mean_of_both_models_and_a_tie_goes_to_the_lower"),
("analyze","verdict","For an interval strictly above zero return 'supported' if supported_above_zero else 'refuted'. Reverse for strictly negative. All other intervals yield 'cannot tell'.","verdict(-1, 1, False) == 'cannot tell'","'supported' if low>0 else 'refuted'","analyze","test_an_interval_that_spans_zero_is_read_in_neither_direction"),
("analyze","equivalence","Strictly positive or negative intervals yield 'the first is higher' or 'the first is lower'. Otherwise yield 'no difference' when entirely within plus or minus EQUIVALENCE_MARGIN (0.03), else 'cannot tell'.","equivalence(-0.01,0.01) == 'no difference'","'no difference' if low<=0<=high else 'cannot tell'","analyze","test_no_difference_needs_the_whole_interval_inside_the_margin"),
("analyze","break_even","Return query count to recover a one-time training cost for equal cost per solve. Each cost is per query. Use numpy for scalar or array pass rates, returning infinity wherever there is no saving.","float(break_even(10, 0.5, 1, 0.5, 3)) == 5","one_time/(other_cost-trained_cost)","analyze","test_the_break_even_point_is_infinite_when_the_trained_model_never_gets_cheaper"),
("analyze","interval","Return two floats for a percentile 95% bootstrap interval. Use numpy.percentile for finite samples. Otherwise take floor and ceiling ranks on n-1 with NaN replaced by negative infinity for lower and positive infinity for upper.","interval(numpy.zeros(15)) == (0.,0.)","tuple(numpy.percentile(resampled,[2.5,97.5]))","analyze","test_a_resample_without_a_value_counts_against_both_readings"),
("latency","scoring_in_progress","A missing registry file means False. Otherwise read a JSON object of job records. Return whether any state equals eval_test.IN_PROGRESS.","not scoring_in_progress(pathlib.Path('absent'))","registry_path.exists()","latency","test_no_latency_run_while_the_test_split_is_being_scored"),
("weights_check","subset","Use random.Random(seed) to sample up to size unique problem_id strings from the sorted IDs. Return (original index, problem object) pairs in input order.","subset([], 5, 2) == []","list(enumerate(problems))[:size]","weights_check","test_the_subset_is_fixed_and_keeps_the_order_of_the_list"),
]

def signature(text):
    return text.split('):\n')[0] + '):' if ' -> ' not in text.split(':\n')[0] else text.split(':\n')[0]+':'

def prompt(name, sig, desc, public='', context=''):
    text = ("Implement this Python function. Return the complete function in one Python code block. "
            "Keep the signature unchanged. Imports math, numpy, random, pathlib and json and named project constants are available.\n")
    if context:
        text += "Earlier repository example:\n"+context+"\n"
    return text+desc+"\n"+sig+("\nExample: assert "+public if public else "")

def tasks():
    rows=[]
    for module,name,desc in train:
        code=get_function(source(EARLY, 'nacre/'+module+'.py'),name)
        rows.append(dict(name=name, prompt=prompt(name,signature(code),desc),code=code))
    items=[]
    for module,name,desc,example,wrong,tests,tname in test:
        file='nacre/'+module+'.py'
        assert subprocess.run(['git','cat-file','-e',EARLY+':'+file],stderr=subprocess.DEVNULL).returncode
        code=get_function(source(LATE,file),name)
        sig=signature(code)
        assert sig.endswith(':') and '\n    return ' not in sig
        check=get_function(source(LATE,'tests/test_'+tests+'.py'),tname)
        check=check.replace(module+'.'+name+'(',name+'(')
        check=check.replace('eval_dev_summary.best_temperature(base)', 'min(k for k,v in base.items() if v == max(base.values()))')
        check=check.replace('assert analyze.verdict(low, high, supported_above_zero=True) == "supported"', 'assert low > 0')
        check=check.replace('assert analyze.verdict(low, high, supported_above_zero=True) == "cannot tell"', 'assert low <= 0 <= high')
        check=check.replace('problem(f"p{number}")','SimpleNamespace(problem_id=f"p{number}")')
        args='pathlib.Path(".")' if 'tmp_path' in check else ''
        check += '\n'+tname+'('+args+')'
        words=lambda s:set(re.findall('[a-z]{4,}',s.lower()))
        ctx=max(rows,key=lambda r:len(words(r['prompt']) & words(desc+' '+sig)))
        items.append(dict(name=name,code=code,public=example,hidden=check,wrong=sig+'\n    return '+wrong,
                          empty=sig+'\n    pass',plain=prompt(name,sig,desc,example),
                          rag=prompt(name,sig,desc,example,ctx['code']),retrieved=ctx['name']))
    return rows,items

if __name__=='__main__':
    a,b=tasks()
    print([(t['name'], t['retrieved']) for t in b])
    Path(__file__).with_name("train.jsonl").write_text(''.join(json.dumps({'messages':[{'role':'user','content':r['prompt']},{'role':'assistant','content':'```python\n'+r['code']+'\n```'}]})+'\n' for r in a))
    Path(__file__).with_name("eval.json").write_text(json.dumps(b,indent=2))
