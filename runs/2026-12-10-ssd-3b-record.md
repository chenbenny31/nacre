# Self-distillation on the 3B model, stages 5 to 7: record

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
