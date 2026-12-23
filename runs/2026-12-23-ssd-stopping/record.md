# Where the 4B self-distillation gain comes from: record

Record of 2026-12-23. Numbers come from `summary.md` here and, where named, from `runs/2026-12-07-ssd-budget/summary.md`. Exploratory: outside the registered plan of the main study. 131 LiveCodeBench v6 problems, one reply a model, the paper's grader.

## Finding

Without the chat format, the untrained base model writes like the paper's distilled model and scores like it: 35.9% against 36.6%, and 31.3% for the base model in chat. The likely cause of the gain is that training moves the base model's bare-prompt behaviour, long reasoning before any code, into chat. This run shows the match. It does not show that training works this way.

- **Style.** 92.4% of bare-prompt replies open with "We are given", 67.2% of the distilled model's and none of the base model's in chat.
- **Token limit.** Cut at any limit from 1,024 to 12,288 tokens, the bare-prompt base model and the distilled model stay within 2.3 points of each other. Both are behind the base model in chat at 4,096 tokens and ahead from 8,192. On 454 problems the distilled model's gain was -3.5, +1.5 and +4.2 points at 4,096, 8,192 and 12,288 tokens (budget study).
- **Stopping is not the cause.** The distilled model lost its stop signal (median end probability 0.0001 where base replies end). Stopped where the base model would stop, it still passes 38.2%, with 6,954 tokens a reply in place of 11,933.
- **No sign of better code writing.** From the same reasoning, the distilled model as writer changes the pass rate by +0.6 points, interval -2.6 to +4.0.

## Limits

- Bare minus chat is +4.6 points, interval -1.5 to +10.7: not clear of zero. Bare base minus distilled is -0.8, interval -6.9 to +5.3: no difference seen, equality not proven.
- The effect of the distilled model's reasoning is +2.5, interval -4.4 to +9.8: cannot tell.
- The paper's released code samples training replies without the chat format; its appendix C.1 says chat format. Which one made the checkpoint is not known.
- One model, one benchmark, one sample a problem. The paper reports that the same model loses on AIME 2024; this explanation has not been tested there.
- 7 intervals were looked at. The token-limit table was computed after the run and is not tested.

## Against the predictions

Held: 11 of 13. The end probabilities (three), tokens with the base model's stopping, both swap effects, the opening, tokens per bare reply, the bare pass rate and both bare differences.

Missed:
- Distilled with the base model's stopping: 38.2%, predicted 32 to 37%. I expected part of the gain to go; none did.
- Bare replies with no closed block: 50 of 131, 38.2%, predicted 10 to 35%.

The reading fixed for this case applies: the prompt format accounts for much of the gain on this model, with no training.

## What would decide it

1. The same bare-prompt run on the other 323 problems of the budget study, for an interval about half as wide.
2. The bare prompt on AIME 2024, where the explanation has to predict a loss.
3. Two trainings that differ only in whether the training replies were sampled in chat format or from the bare prompt.

## Files left out of the repository

The replies (`bare.log.jsonl`, `swap-*.jsonl`), the end probabilities (`end-*.npz`, 15 MB), server logs and grading folders. `scripts/ssd_stopping.py` makes them again.
