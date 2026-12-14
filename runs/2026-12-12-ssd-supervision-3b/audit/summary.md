# 3B supervision study, gate A: data audit

Built by `scripts/ssd_supervision_audit.py` from the main study's saved APPS replies (`runs/2026-12-03-distill`) and the APPS reference solutions. Do not edit.

N = 220 problems a condition, one example each.

## Groups

Replies of the base model, 8 a problem, 0.8 / top-p 0.95. Training and held-out problems are introductory function problems only.

| Group | Passing of 8 | Problems, all kinds | Introductory function problems | Held out | Dropped as near duplicates | Left for training |
| --- | --- | --- | --- | --- | --- | --- |
| frequent | 6 to 8 | 470 | 464 | 40 | 0 | 424 |
| rare | 1 to 3 | 279 | 260 | 40 | 0 | 220 |
| unsolved | 0 | 912 | 641 | 40 | 1 | 600 |

Near duplicates: a training statement sharing at least 50% of its word 5-grams with one of the 226 test problems or the 120 held-out problems. 1 such pairs, 1 training problems dropped.

## Reference solutions

| Group | Problems | With a reference that passes every test | Without |
| --- | --- | --- | --- |
| rare | 220 | 220 | 0 |
| unsolved | 600 | 592 | 8 |

907 references run, in 18 s on 12 workers. The first that passes and fits the trainer's 2048 tokens is used; 37 references are longer and were not run. Problems where a longer reference listed before the one used was not run: 1 (3046). Rare problems without a reference: 0% (stop above 33%).

## Training sets

One example a problem. A, C and D share their problems. B and E are drawn at random to C's statement lengths in 5 equal-count bins (shortfall: B 0, E 0). Every reply is the code alone in one python block, its comments removed with Python's tokenizer where the syntax tree stays the same; a reply whose tree would change keeps its comments. Over length: sequences longer than 2048 tokens, which the trainer would drop.

| Condition | Problems | Reply tokens with comments, total | Reply tokens, total | Reply tokens, mean | Stripped, syntax tree unchanged | Over length | Statement words, median | Statement words, mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 220 | sampled in gate B | sampled in gate B | sampled in gate B | sampled in gate B | sampled in gate B | 122 | 141 |
| B | 220 | 22393 | 18517 | 84 | 220 of 220 | 0 | 124 | 139 |
| C | 220 | 32953 | 25217 | 115 | 220 of 220 | 0 | 122 | 141 |
| D | 220 | 15637 | 15476 | 70 | 220 of 220 | 0 | 122 | 141 |
| E | 220 | 18385 | 17993 | 82 | 220 of 220 | 0 | 122 | 150 |

## Grading time from earlier sessions

The main study's filter ran the tests of 14,320 APPS replies in 458 s on 12 workers (`runs/2026-12-03-distill/distill.json`).
