# Handout: what kind of training data, if any, moves the 3B model?

For: Claude Code, working in the nacre repository.
Owner: Benny. Written 2026-12-12. Follows stages 1 to 8 of the self-distillation study (record:
`runs/2026-12-10-ssd-3b-record.md`). Runs before `handout-ssd-size-or-type.md`, which waits.
Local card only, 24 GPU-hours at most; about 9 expected, not yet measured.

## 1. Where things stand

Stages 3 to 7 trained Qwen2.5-Coder-3B-Instruct on its own replies in eight ways; none came out
"higher" than base on the 226 LiveCodeBench test problems. Two results bear directly on this
handout:

| Comparison | Estimate | 95% interval | Source |
| --- | --- | --- | --- |
| Own passing APPS replies (S2) minus own unchecked APPS replies (`ctrl-swapped`), same 875 problems, 1,592 each | +0.4 | −0.9 to +1.6, no difference | `runs/2026-12-04-eval-test/summary.md`, outside that study's plan |
| Own passing LiveCodeBench replies minus base (stage 7) | +0.4 | −1.9 to +2.8, no difference | `runs/2026-12-10-ssd-verified-3b/summary.md` |

So checking replies against tests has already made no difference once, on mostly easy APPS
problems. What has not been tried: training on the rare successes alone, training on reference
solutions, and training on problems the model never solves.

The data for this already exists. `runs/2026-12-03-distill/` holds 8 replies from the base model
(0.8 / top-p 0.95, up to 2,000 tokens) for each of 1,790 APPS problems, with test outcomes;
`data/raw/apps/train.jsonl` holds the reference solutions. Counted from `filtered.jsonl` (gate A
counts again):

| Group | Replies passing, of 8 | Problems | Of those, introductory function problems |
| --- | --- | --- | --- |
| Frequently solved | 6 to 8 | 470 | 464 |
| Rarely solved | 1 to 3 | 279 | 260 |
| Unsolved | 0 | 912 | 641 |
| (not used) | 4 to 5 | 129 | 123 |

The rarely solved group sets the size. Of its 279 problems, 127 have exactly one passing reply
and 147 have two or more distinct ones, so one example a problem is the most every condition can
have. Almost all usable problems are introductory function
problems; the LiveCodeBench test set is a mix of function and stdin problems. Report that limit.

## 2. Questions and conditions

Five adapters, each with its whole training set (no shared part):

| Adapter | Training data | Problems |
| --- | --- | --- |
| A | own replies, unchecked, newly sampled | rarely solved, the same as C |
| B | own passing replies | frequently solved |
| C | own passing replies | rarely solved |
| D | reference solutions | exactly C's problems |
| E | reference solutions | unsolved |

Primary comparison: **C minus base.** Does training on its own rare successes improve the
original model? Verification could beat unchecked training and still leave the model below base,
so this is asked directly.

Secondary comparisons, each changing one thing:

| Comparison | What changes | Question |
| --- | --- | --- |
| A minus base | — | Does unchecked self-distillation lower the model here too, as in stages 5 and 6? |
| C minus A | checked or not, same problems | Does verification help where most replies fail? |
| C minus B | easy or hard successes, both checked | Does concentrating on rare successes help? |
| D minus C | own or reference solution, same problems | Is the model's own supervision the limit? |
| E minus D | within reach or beyond, both references | Does the model need solutions it cannot produce? |

**Departure from the proposal that led to this handout:** A uses C's problems, not B's. On
frequently solved problems 6 to 8 of 8 replies pass anyway, so unchecked and checked training
sets would be nearly the same; the main study measured that case already (section 1). On
rarely solved problems at most 3 of 8 pass, so the two sets differ in most examples.

A is sampled again (seed 1, same setting as the saved replies) rather than drawn from the saved
8, so that it shares no reply with C. It is self-distillation on APPS prompts at 0.8, not the
paper's recipe; stage 6 found no difference between 0.6 and 1.6 on this model.

Out of scope: training capacity (rank, full fine-tuning, epochs). Every adapter keeps the main
study's QLoRA settings: rank 16, alpha 32, learning rate 1e-4, cosine, gradient accumulation 16,
2 epochs.

## 3. Ground rules

The rules in the user's `AGENTS.md` apply. In particular:

1. `predictions.md` is written after gate B and before the main run, and not edited afterwards.
2. Every number in a report comes from a `summary.md` built by a script.
3. No download, install or rented card. Keep the card's memory share at 0.69 or below.
4. Rehearse the whole runner on a few problems before the main run.
5. No commits. At the end, hand over the `git add` and `git commit` commands.

## 4. Gate A: the data audit (CPU only), then stop

A's replies are sampled at the start of gate B; this gate only fixes A's problems.


1. **Reserve the held-out APPS problems first:** 120 introductory function problems drawn at
   random (seed 6), 40 each from the frequently solved, rarely solved and unsolved groups. No
   training set may use them or a near-duplicate (50% of word 5-grams shared, as in the main
   study).
2. **Verify every reference solution** in the existing sandbox against all of its problem's
   tests. Only passing ones count. Report how many problems keep at least one.
3. **Normalize the format of every training reply in B to E:** the code alone, in one fenced
   `python` block, using the problem's starter-code signature. Prose in the model's own replies
   is removed too, so that no condition differs in format. A's replies get the same treatment
   in gate B.
4. **Fix N.** One example a problem (section 1), N problems a condition, the same for all five:
   - A, C and D share their N problems exactly.
   - B and E are drawn at random from their groups, matched to C on statement length by
     quintile.
5. **Check overlap** of every training statement against the 226 test problems and the 120
   held-out problems.
6. **Report per condition:** N, reply tokens (mean and total) for B to E, statement length.
7. **Measure grading time** from earlier sessions' logs, for the projection.

Post the table and stop. If N is below 150, say so: Benny decides whether to go on.

## 5. Gate B: pilot and sensitivity (about 1 GPU-hour), then stop

The pilot sizes the experiment. Its adapters are not part of the result.

1. Sample A's replies:
   - one reply a problem on A's N problems, seed 1;
   - the setting of the saved replies (0.8 / top-p 0.95, up to 2,000 tokens).

   Normalize them as in gate A and record the share that passes. A takes them unchecked.
2. Train A with 3 seeds, and evaluate each on LiveCodeBench pass@1 and held-out APPS
   (section 6). This measures the spread between training seeds, which no stage so far has
   measured.
3. Estimate the per-problem spread of paired differences between two adapters from saved
   outcomes: S2 against `ctrl-swapped` (`runs/2026-12-04-eval-test`), and stage 7's adapters.
4. **Simulate the analysis of section 7.** Use 10 seeds a condition, 226 problems (and 120 for
   held-out APPS), the same resampling and the same interval levels. Find the smallest true
   difference detected with 80% power. Three seeds give only a rough spread, so run the
   simulation at the upper end of that spread's 80% interval as well as at the estimate.
5. Project the GPU-hours and the CPU grading hours of the main run, server restarts included.

**Go on only if** the smallest detectable difference for the primary comparison, at the upper
end of the seed spread, is at most 3 points, the same as the equivalence margin, and the
projection stays under 24 GPU-hours. Otherwise post the
numbers and stop. Benny may then cut the seeds, drop best of 8 or stop the study.

## 6. Main run

- 10 training seeds a condition: 50 adapters. Seeds 1 to 10, the same list for every condition.
- Evaluation of base and every adapter:
  - **LiveCodeBench:** the 226 test problems, the main study's prompt, the official evaluator
    on public and hidden tests, last closed block, seed 6. pass@1 at 0.2 / top-p 0.95,
    3 samples (primary).
  - **Held-out APPS:** the 120 problems, the same settings, the main study's sandbox.
  - **Own training problems:** each adapter on the problems it trained on, same settings, set
    against base on those problems. Learned or not, as opposed to generalizes or not.
  - **Best of 8** on LiveCodeBench at 0.6 / top-p 0.95, chosen by the public tests
    (`nacre.select`), with whether any of 8 passes.
- Counted, not tested: problems newly solved and solved problems lost, against base; reply
  length; distinct candidates among the 8; training loss at the start and end. Results are also
  grouped by the base model's success on the problem.
- Serve several adapters at a time to save restarts.

Estimates from earlier records, to be replaced by gate B's projection:

| Step | Per adapter | Source |
| --- | --- | --- |
| Training, about 200 examples, 2 epochs | about 2 min | 1,592 examples took 724.5 s, `runs/2026-12-03-distill/train-distilled/train.json` |
| LiveCodeBench pass@1 | about 95 s | 92 to 97 s a cell, `runs/2026-12-10-ssd-verified-3b/eval/cells.csv` |
| LiveCodeBench best of 8 | about 175 s | 172 to 175 s, same file |
| Held-out APPS and own training problems | about 2.5 min | estimate, not measured |

Roughly 8 to 10 minutes an adapter, so about 8 GPU-hours for 50, before restarts.

## 7. Analysis and wording

- The estimate is the mean over 10 seeds of the per-problem pass@1, differenced between
  conditions.
- Intervals: resample the 226 problems (paired across conditions) and, inside each condition,
  its 10 seeds; 10,000 resamples. Seeds are not paired across conditions: the training data
  differ, so seed 3 of A and seed 3 of C share nothing but the number.
- **Primary:** C minus base on LiveCodeBench pass@1, 95% interval.
- **Secondary, LiveCodeBench:** the five comparisons of section 2, adjusted for five: 99%
  intervals.
- **Secondary, held-out APPS:** C minus base and the five, adjusted for six: 99.2% intervals.
- 12 intervals in all; say so.
- **Readings:**
  - "Higher" needs the adjusted interval above zero.
  - "No difference" needs it inside ±3 points.
  - Anything else is "cannot tell".
- Best of 8, the training-problem results and the counts are descriptive. No verdict comes from
  them.

Readings fixed now:

| Result | Reading |
| --- | --- |
| C higher than base | Training on its own rare successes improves the 3B model. With C higher than A as well, the original training sets underperformed because they held mostly easy successes. |
| C no difference from base | Rare successes do not improve the model by 3 points or more. |
| A lower than base | Unchecked self-distillation lowers the model on APPS prompts too. |
| A no difference from base | Unchecked self-distillation neither helps nor hurts by 3 points or more here. |
| A "cannot tell" against base | Inconclusive. Not a failure. |
| C higher than A | Verification matters when most replies fail. |
| C higher than B | Rare successes teach more than easy ones. |
| D higher than C | On the same problems, reference solutions are better supervision than the model's own. |
| E higher than D | References to problems the model never solved transfer better than references to ones it rarely solved. |
| Gains on held-out APPS only | The adapters gain on APPS but this does not carry to LiveCodeBench. |
| Training problems up, held-out flat | The adapters fit their examples but do not generalize. |
| Training problems flat for all | No measurable gain even on the training problems. The cause is not resolved. |
| All "cannot tell" | The experiment cannot resolve differences of this size. |

None of these says anything about model size. A gain in D or E is ordinary fine-tuning on
references, not self-distillation; word it so.

## 8. Stop conditions

Stop and report instead of going on if:

- Gate A leaves fewer than 150 problems in a condition, or more than a third of C's problems
  have no reference that passes.
- Gate B's smallest detectable difference passes 3 points, or its projection passes 24
  GPU-hours.
- Any adapter's replies come back empty or without code at a rate far above base. That was the
  main study's broken control; check its training file first.
- The desktop loses its share of the card, or a server crashes twice in one step.

## 9. Outputs

- `runs/<date>-ssd-supervision-3b/`, containing:
  - `audit/` (gate A), `pilot/` (gate B);
  - `predictions.md`, `env.txt`, `harness/`;
  - the training and evaluation directories;
  - `summary.md`, built by a new `scripts/ssd_supervision_summary.py`.
- A dated section in `runs/2026-12-10-ssd-3b-record.md`, covering:
  - what ran, and the results against the predictions;
  - departures and faults;
  - GPU and CPU hours.
- The `git add` and `git commit` commands.
