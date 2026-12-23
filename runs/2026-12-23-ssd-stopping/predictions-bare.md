# Part 3, the base model without the chat format: predictions

Written 2026-12-23 after parts 1 and 2 were started and before any of their full results. Not edited afterwards. Seen before writing: the end probabilities of 3 rehearsal problems (base model 1.0 where its replies ended, distilled model 0.0002 to 0.06), and the probe of 2026-12-07 on 48 training prompts, in which 35 of 48 bare-prompt replies of the base model were cut off at 4,096 tokens and 34 opened with "We are given".

**Why.** The paper's released code (apple/ml-ssd, commit 2637d20, `data_generation/generate.py`) samples the training replies from the bare prompt, with no chat format, and then trains on them inside the chat format. It does not record which replies were cut off. So the training may mostly teach the model to answer a chat as it already answers a bare prompt.

**Run.** The untrained base model on the same 131 problems with the paper's evaluation prompt and no chat format. Everything else is the base cell's: 0.7, top-k 20, top-p 0.8, one sample, seed 0, 12,288 tokens, the paper's grader. A reply is closed at its second closed code block, because this card takes hours for replies that repeat to the limit. The saved replies of both models have a pass rate under the same rule: base 31.3%, distilled 36.6%.

**Intervals, 95%:** bare minus chat, base model; bare base minus distilled. Two.

| Quantity | Prediction |
| --- | --- |
| Replies that open with "We are given" in the first 300 characters | over 60% |
| Tokens per reply, mean | 4,500–9,000 |
| Replies with no closed block | 10–35% |
| Pass rate, closed at two blocks | 32–39% |
| Bare minus chat, base model | 0 to +8 points; interval clear of zero, 1 chance in 5 |
| Bare base minus distilled | −6 to +4 points |

**Readings, fixed now.**
- The bare base model writes like the distilled one and its pass rate is nearer the distilled model's than the chat base model's: the prompt format accounts for much of the gain on this model, with no training.
- It writes like the distilled one and passes no more than in chat: the style alone is not the gain, and training added something.
- It does not write like the distilled one: the hypothesis fails.
- 131 problems with one reply cannot show a difference under about 7 points. This part can find a strong effect or point the next run; it cannot prove the two models equal.
- The released code may differ from the code that made the checkpoint. The paper's text says chat format.
