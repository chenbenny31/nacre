# Where the 4B self-distillation gain comes from: predictions

Written 2026-12-23 before the run. Not edited afterwards. Exploratory: outside the registered plan of the main study, on replies that were already saved and graded.

**Question.** In `runs/2026-12-07-ssd-paper-protocol` the paper's distilled 4B model passed 38.2% of 131 problems and its base model 31.3%. The distilled model wrote 11,933 tokens a reply against 2,338, hit the 12,288-token limit on 126 replies, and repeated itself: a median of 13 code blocks with 2 distinct. Is the gain in the weights, in the longer text the model reads back, or in not stopping?

**Known before writing this.** The numbers above, and the tokens up to the first closed code block: median 2,700 for distilled (26 replies never close one) and 999 for base.

**Part 1, stopping.** Both models read both sets of saved replies. At every position the probability of an end token is taken at temperature 1, under each model's own evaluation sampling, and for the base model under the recipe's training sampling (1.6, top-k 20, top-p 0.8). Then the distilled model's text is stopped with the base model's end probabilities, and the last closed block at each possible stop is graded. That gives the expected pass rate of "distilled model, base model's stopping" without new generation.

**Part 2, swap.** Each reply is cut at its first code fence. Each model then writes the code from its own reasoning and from the other's: 4 samples, 0.7, top-k 20, top-p 0.8, for both writers. Only problems where both replies close a first block count.

**Intervals, 95%, problems resampled:** gain left with the base model's stopping; gain lost by it; effect of whose reasoning; effect of who writes. Four, plus the known total gain.

| Quantity | Prediction |
| --- | --- |
| End probability where base replies ended, base model, median | above 0.9 |
| The same positions, distilled model, median | below 0.1, 7 in 10 |
| The same positions, base model under the training sampling, median | above 0.9 |
| Distilled with the base model's stopping, pass rate | 32–37%, so part of the gain goes |
| Its tokens per reply | 3,000–7,000 |
| Effect of the distilled model's reasoning, same writer | 0 to +6 points |
| Effect of the distilled model as writer, same reasoning | −2 to +2 points |

**Readings, fixed now.**
- The distilled model's end probability is far below the base model's under the training sampling: the recipe's own target does not explain the lost stopping. It then comes from how the training data or the loss treats the end of a reply, not from reshaping token probabilities.
- Most of the gain goes with the base model's stopping: the gain is mostly behaviour after the first answer.
- The writer matters and the reasoning does not: the weights write better code. The reverse: the gain passes through the text.
- 131 problems with one reply each cannot tell effects under about 7 points between different texts. Comparisons on the same text are sharper. A wide interval is reported as "cannot tell".
