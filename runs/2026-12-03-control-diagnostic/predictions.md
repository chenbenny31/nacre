# Control diagnostic predictions

Written on 2026-12-03 before the run. Not edited afterwards.

This session is outside the design's plan. It was decided after the dev evaluation
(`runs/2026-12-03-eval-dev`) was read. Its adapters are not used for A1: the control of the
experiment stays `ctrl`, whatever this session shows.

## Question

In the dev evaluation the control adapter `ctrl` gave replies whose code is only the prompt's
placeholder line, `# YOUR CODE HERE`; the base and the distilled model gave none. A one-off
check counted 16 such replies among its 156, and one such reply among the 1,592 examples it
was trained on. This session's summary counts both again by script.

Does that one training example cause the behaviour?

## Conditions

- Code at commit `6e30350` plus `scripts/diagnose_control.py`, copied to `harness/` here.
- Two new adapters, trained with `python -m nacre.distill.train` and the settings `ctrl` had:
  - `ctrl-swapped`: `train_ctrl.jsonl` with the placeholder-only reply replaced by the next
    reply the control's draw takes for that problem. Same 1,592 examples in the same order,
    so the order of training steps is the same.
  - `ctrl-repeat`: `train_ctrl.jsonl` unchanged, trained a second time. Training is not
    bit-reproducible, so this shows what a second run on the same data does.
- One server start with `ctrl`, `ctrl-swapped` and `ctrl-repeat`. The 52 dev problems, one
  sample at temperature 0.2, seeds 1 to 3, 128 concurrent sequences, as in the dev
  evaluation. The desktop shares the GPU.
- `ctrl` is sampled again with the same seeds, to see that its count repeats.

## Comparisons, thresholds and readings

The quantity is the number of placeholder-only replies among an adapter's 156. At most 2 is
"gone", 8 or more is "remains", 3 to 7 is "unclear".

| `ctrl-swapped` | `ctrl-repeat` | Reading |
| --- | --- | --- |
| gone | remains | The one example is enough to cause it: two runs with it show it, the run without it does not. A1 as trained hangs on one draw of the control set. |
| remains | remains | The example is not needed. The behaviour comes from the control data or its training in some other way. |
| gone | gone | A second run on the same data does not show it: a property of the first training run, and no reading about the example. |
| remains | gone | Run-to-run variation; no reading about the example. |
| unclear in either | | No reading. |

If `ctrl` sampled again does not "remain", sampling does not repeat and no reading is made.

Three counts are read. There is one training run per arm, so this says what these runs did,
not how often a training run does it. Pass counts are descriptive.

## Expected

- `ctrl` sampled again: 12 to 20 placeholder-only replies. 90 to 125 of its 156 replies have
  the same text as in the dev evaluation: in the rehearsal one adapter served under three
  names gave the same text for 22 to 25 of 36 replies, so a seed does not fix a reply.
- `ctrl-swapped`: 0 to 2, gone.
- `ctrl-repeat`: 8 or more, remains. I hold this less firmly than the line above.
- `ctrl-swapped` passes 21 to 30 of 156 replies, between what `ctrl` and the distilled model
  passed in the dev evaluation.
- Each training run takes within 10% of the 723 seconds of `ctrl`, and its last-tenth loss
  is within 5% of 0.087.
- No blocking difference between the evaluators.
