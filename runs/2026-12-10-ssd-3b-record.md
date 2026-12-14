# Self-distillation on the 3B model, stages 5 to 8: record

Record of 2026-12-10. Numbers come from the three studies' `summary.md` files; each study's
`predictions.md` was written before its run. Outside the registered plan of the main study.

## Question

Can the gain the paper reports for self-distillation on its 4B model be repeated on the main
study's 3B model, on one 16 GB card? Earlier stages showed that the 4B checkpoint's gain grows
with the token limit (−4.2, +2.4, +5.5 points at 4,096, 8,192 and 12,288 tokens) and that the 3B
model's plain replies are too short for a limit to matter. Stages 5 to 7 changed what the 3B
model trains on.

## What ran

| Stage | Directory | Training replies | Adapters | Card time |
| --- | --- | --- | --- | --- |
| 5 | `2026-12-10-ssd-reason-3b` | 1,800 unchecked replies that reason first, rStar prompts, 1.6 | whole, cut to 1,024 / 512 / 256 tokens, 8 epochs | 6.5 h |
| 6 | `2026-12-10-ssd-temperature-3b` | 1,800 unchecked plain replies at 0.6, 1.0, 1.6 | one per temperature | 1.9 h |
| 7 | `2026-12-10-ssd-verified-3b` | 608 passing replies each, 777 earlier LiveCodeBench problems | reasoning, plain | 1.3 h |

Every adapter was evaluated on the main study's 226 test problems, with its prompt, seed 6, alone
(0.2, 3 samples) and as best of 8 (0.6, chosen by the public tests). Card time is from the
runners' start and end lines. No cloud host was used; there was no cost in money.

## Results

None of the 26 intervals across the three studies reads "higher".

- **Unchecked self-distillation lowers the 3B model by about 2 points, whatever is varied.**
  Stage 5's whole-reply adapter −1.8 (cannot tell); stage 6's adapters −2.4 (lower), −1.9
  (cannot tell) and −2.5 (lower). Reply length in training (stage 5: +1.2, +1.2, +0.6 against
  1,024, 512 and 256 tokens), epochs (8 against 1: −1.6) and temperature (0.6 against 1.6: +0.1)
  changed nothing measurable.
- **Reasoning costs the 3B model points.** Asked to reason, base is 2.7 points lower (stage 5,
  interval −5.5 to −0.0). Its pass rate stops rising at 2,048 tokens (13.1 at 1,024, 14.0 at
  2,048 and 4,096), while the plain model is at 16.4 already at 256. A larger context has
  nothing to unlock for this model; that is the difference from the 4B checkpoint.
- **Training on passing replies stops the loss but adds nothing.** Plain: +0.4 (no difference).
  Reasoning: −1.2 against base, +1.0 against base asked to reason.
- **Best of 8 is unchanged by any adapter** (estimates −0.9 to +1.3, all "cannot tell").

Across the studies, not tested: the base cell rerun with the same seed gave 16.7, 17.1 and 16.7,
and base best of 8 gave 22.1, 21.7 and 22.6. With 8 samples, at least one passed on 23.9% to
24.8% of problems for base and on 21.7% to 23.0% for stage 6's unchecked adapters.

## Against the predictions

Missed:
- Stage 5: sampling cut-off share 0.2% (predicted 1% to 6%). Replies that reason first, unasked,
  99.4% (predicted 60% to 95%). Replies without code from the 256-token adapter: 0.9%
  (predicted 3% to 40%). Base asked to reason at 512 tokens minus at 4,096: −10.0, at the edge
  of −10 to −2.
- Stage 6: the 0.6 adapter minus base −2.4 (predicted −2 to +1.5).
- Stage 7: every expected value held.

The readings that the predictions fixed for "nothing higher" apply to all three: the paper's
benefit does not repeat on the 3B model on this card, and best of 8 stays the better use of it.

## Departures and faults

- Stage 5's first start stopped before sampling: the sub-session directories had no
  `predictions.md`, which the rehearsal does not check. The runner now writes a pointer file;
  restarted at midnight, no reply lost.
- Comparison names with a comma were cut by the YAML reader in stage 5's table ("best of 8",
  "the paper's decoding"). The numbers are not affected; stages 6 and 7 quote the names.
- Stage 7 departs from the paper's recipe by design: it uses tests.
- `scripts/ssd_distill.py` gained `prompt_format: plain` for stage 6, so that training and test
  prompts match.
- Stage 4 (`2026-12-09-rft`) and the bare-prompt 3B run (`2026-12-09-ssd-recipe-bare-3b`) were
  stopped before any result; their files are not results.

## Stage 8: Qwen3-1.7B, thinking (2026-12-11)

Directory `2026-12-11-ssd-think-1p7b`. Question: is the 3B result about size or about type? A
smaller model built to think at length, Qwen3-1.7B, was first gated: thinking must be "higher"
than answering directly on the 226 test problems within 8,192 tokens, the most the card holds.

The gate did not pass, so nothing was trained. Thinking minus answering directly: +3.7 points,
interval −0.1 to +7.5, "cannot tell" (18.7 against 15.0). Only 24.8% of thinking replies closed
their thinking within 8,192 tokens and 76.8% were cut off; mean length 7,153 tokens. Thinking
passed more easy and medium problems (63.1 and 9.9 against 48.8 and 5.2) and no hard one (3.0
answering directly). On this card the binding limit is the context, not the model: the paper's
checkpoint showed the same, losing at 4,096 tokens and gaining from 8,192 up. Whether size or type
decides stays open; it needs a card that holds several times 8,192 tokens per sequence.

Against the predictions: base thinking 18.7 and directly 15.0 held; the difference +3.7 lies in
the expected +2 to +15, but the predicted "higher" (3 chances in 4) did not come. Missed: replies
that close their thinking 24.8% (predicted 40% to 75%), mean length 7,153 (predicted 4,500 to
7,000). The predictions were set after a rehearsal of 48 sampling prompts and 6 test problems,
as they say. The switch to dropping cut-off training replies was fixed before the gate and never
came into use. Card time 2.0 hours; the model download was 4.1 GB.

## Supervision study: what the 3B model trains on (2026-12-13)

Directory `2026-12-12-ssd-supervision-3b`, plan `handout-ssd-supervision-3b.md` with the revisions
in `pilot-early/predictions.md`; numbers from `main/summary.md`. Question: which training data,
if any, moves the 3B model? Five conditions of 220 examples, 10 seeds each, 50 adapters: A, its
own unchecked replies on rarely solved problems; B, its own passing replies on frequently solved
problems; C, its own passing replies on rarely solved problems; D, reference solutions to C's
problems; E, reference solutions to unsolved problems. The first gate B (`pilot/`) stopped on
sensitivity (4.3 points against 3); the revised gate B (`pilot-early/`) moved the primary to the
777 earlier LiveCodeBench problems and passed (2.2 points).

The primary reads "higher": C minus base on the 777 earlier problems is +1.5 points, 95%
interval +0.1 to +2.8 (24.5 against 23.0). The interval also lies inside ±3, so the gain is real
on this set but small. It does not carry to the 226 newer test problems: C minus base there is
−2.4, interval −5.7 to +0.4, "cannot tell", and A, B and C all sit 1 to 2.3 points under base
(15.4, 15.8, 14.5 against 16.8). The model may have seen some of the earlier problems in
pretraining (possible, not verified), so the difference between the two sets says nothing about
cause. On the 120 held-out APPS problems C minus base is +4.4, interval +0.05 to +9.7, "higher",
its lower end barely clear of zero.

Of the other registered intervals on the earlier problems: A minus base +0.3, "no difference";
C minus A +1.2, interval +0.03 to +2.4, "higher" (checking replies adds about a point); C minus B
+0.1, "no difference" (rare against frequent problems does not matter); E minus D +0.1, "no
difference". D minus C is −12.2, "lower", and D minus C is "lower" on all three sets: training on
reference solutions about
halves the model on the earlier problems (12.3 against 23.0) and cuts it to a third on the test
problems (5.5 against 16.8).
D and E start training at a loss of 0.74 and 0.85 against 0.13 to 0.20 for the model's own
replies, and afterwards write longer replies (404 and 571 tokens against 324 for base) that are
cut off at 4,096 tokens more often (7.6% and 11.3% without code against 3.1%). 18 intervals were
looked at; best of 8 and the rest are counted, not tested.

The table by base's success on a problem is selected on base's own 3 samples, so it carries
regression to the mean: every condition, D and E included, gains about 3 points on problems base
failed and loses on problems base solved. It does not show that training helps hard problems.

Against the predictions: held were base on the earlier and test problems (23.0, 16.8), A minus
base on all three sets, B minus base (+1.4), C minus base (+1.5 in −1 to +2; the "higher"
reading was given 1 chance in 4), C minus A, C minus B, E minus D, the primary's half-width
(1.35 against 1.2 to 2.0) and base without code (3.1%). Missed: base on held-out APPS (38.6
against 37.5 ± 0.5; the pilot measured base with the same seed and settings, and against its
23.3 the primary would be +1.2); D minus C (−12.2 against −2 to +1); D and E on held-out APPS
(−8.3 and −4.7 against 0 to +5); C on its own training problems (+16.7 against +1 to +4), B
(+2.3), D (−2.4) and E (+3.4) just outside theirs; D and E without code (7.6% and 11.3% against
under 6%); GPU time 18.8 hours (11 to 15: the pilot timed only A, and D and E generate 2.5 to 4
times slower); CPU grading 8.6 hours (9 to 12). On the test problems 3 of 6 intervals read
"cannot tell", 2 "no difference" and 1 "lower", against "mostly cannot tell".

Departures and faults: the summary script was changed during the run, before it ran, to read only
groups marked done; all five groups finished, so its output is the same, and `main/harness/` now
holds the version that ran. E-s3 reached 13.0% without code against a stop line of 13.1%; no
adapter crossed it. No group was resumed, no server crashed, and the desktop kept its share of the
card. GPU time 18.8 of the 24-hour budget: training 1.5, evaluation 17.3.
