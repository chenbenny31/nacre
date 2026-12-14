# Handout: does self-distillation fail on the 3B model because of its size or its type?

For: Claude Code, working in the nacre repository.
Owner: Benny. Written 2026-12-12. Follows stages 1 to 8 of the self-distillation study (record:
`runs/2026-12-10-ssd-3b-record.md`). Arm A runs on the local card; its card time is measured at gate A (a guess
before measuring: one to two days).
Arm B needs a rented card and runs only on Benny's word.

## 1. Where things stand

Self-distillation minus base, pass@1 points, paired bootstrap, 95% interval:

| Model | Who trained it | Base reply, mean tokens | Result | Source |
| --- | --- | --- | --- | --- |
| Qwen3-4B-Instruct-2507 | the paper's released checkpoint | 2,073 (distilled 6,444) | −4.2 at 4,096 tokens (lower); +2.4 at 8,192 (cannot tell); +5.5 at 12,288, interval +1.5 to +9.5 (higher); 454 problems | `runs/2026-12-07-ssd-official-fix/2026-12-07-ssd-budget/summary.md` |
| Qwen2.5-Coder-3B-Instruct | us, QLoRA | 354 | no interval of 26 reads "higher"; unchecked replies cost about 2 points; 226 problems | stages 5 to 7, the record |
| Qwen3-1.7B, thinking | nobody; gate only | 7,153, 76.8% cut off at 8,192 | thinking minus answering directly +3.7, interval −0.1 to +7.5 (cannot tell) | `runs/2026-12-11-ssd-think-1p7b/summary.md` |

Reply lengths for the 4B come from `runs/2026-12-07-ssd-budget/summary.md`, the 12,288 cells.

What this supports: on this card the released 4B checkpoint gains only once its longer replies
fit, and our 3B model gains in none of the variants tried.

What it does not establish:

- **That our pipeline can produce the gain at all.** We never trained a 4B ourselves. Stage 3b
  (`runs/2026-12-07-ssd-recipe-4b`) has only its predictions; it never ran. Our training differs
  from the paper's in method (QLoRA rank 16 against full fine-tuning) and in size (about 1,000
  to 2,000 sequences against about 80,000).
- **Size against type.** Stage 8 stopped at its gate, so the small reasoning model was never
  trained.
- **That 8,192 tokens is the most the card holds.** The record and `configs/ssd_think_1p7b.yaml`
  say so, but the stage-8 server log reports a KV cache of 58,880 tokens at memory share 0.69
  (5.75 sequences of 10,240). One sequence of 32,768 tokens fits. The limit at 8,192 was time,
  not memory. Add a dated correction to the record; do not rewrite the stage-8 text.

## 2. The question

1. Arm A: trained on its own thinking replies, does Qwen3-1.7B gain over its base once the
   thinking fits (32,768 tokens)? A gain here means a model smaller than the 3B gains when it
   reasons at length: type, not size.
2. Arm B, only if arm A shows no gain: does our pipeline raise Qwen3-4B-Instruct-2507 at 12,288
   tokens, where the released checkpoint gains +5.5? If yes, arm A's null points to size or to
   the 1.7B model. If no, the pipeline is the limit, and arm A's null says nothing about size.

Arm A comes first because it costs no money, and a gain there answers the question alone.

## 3. Ground rules

The rules in the user's `AGENTS.md` apply. In particular:

1. `predictions.md` is written after gate A and before gate B, and not edited afterwards.
2. Every number in a report comes from a `summary.md` built by a script.
3. Copy the paper's released settings. If the paper or its released code gives settings for
   thinking models, use them; that has not been checked. Only differences the card forces are
   allowed, and each is written down as a departure.
4. No download, install or rented card without Benny's yes. The Qwen3-1.7B weights are already
   on disk at revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e.
5. The desktop shares the card: keep the memory share at 0.69 or below.
6. No commits. At the end, hand over the `git add` and `git commit` commands.

## 4. Gate A: measure on the local card, then stop

No result is read here; these runs are for sizing only and go in `runs/<date>-ssd-think-32k/sizing/`.

1. Serve Qwen3-1.7B with `max_model_len` 34,816 (32,768 out plus the prompt) at memory share
   0.69. Record the KV cache size the log reports.
2. 20 test problems drawn at random (seed 6), thinking on, the model card's 0.6 / top-k 20 /
   top-p 0.95, up to 32,768 tokens, 1 sample each. Record mean length, the share that closes its
   thinking, the share cut off, and tokens per second.
3. 48 prompts from the paper's pool at 1.6 / top-k 20 / top-p 0.8, up to 32,768 tokens, the same
   records. The stage-8 rehearsal cut off 31 of 48 at 8,192.
4. One training step at 32,768 tokens with the settings of section 5: peak memory and seconds.
   `scripts/ssd_distill.py` already takes the loss in pieces; check that it fits.
5. Project the card time of each step in section 5 from these numbers.

Post a short table and stop. Benny picks the limit and whether best of 8 runs (section 8).

## 5. Arm A conditions

As stage 8 (`configs/ssd_think_1p7b.yaml`, `configs/ssd_think_gate.yaml`), except:

| Setting | Stage 8 | Arm A |
| --- | --- | --- |
| Token limit, sampling and evaluation | 8,192 | 32,768, or the limit picked at gate A |
| `max_model_len` | 10,240 | limit plus 2,048 |
| Concurrent sequences | 32 sampling, 24 evaluation | what the KV cache holds, from gate A |
| Training `max_length` | 10,240 | limit plus 2,048 |

Unchanged: the main study's 226 test problems and chat prompt, the official evaluator on public
and hidden tests, the last closed code block, seed 6, 3 samples a problem. Sampling from 1,200
prompts drawn at random (seed 1) from the paper's rStar-Coder pool, one reply each, no tests;
cut-off replies dropped, then empty replies and the shortest tenth. QLoRA rank 16, alpha 32,
learning rate 1e-4, cosine schedule, gradient accumulation 16, 2 epochs.

Steps, each with its own sub-directory:

1. Gate B: base thinking and base directly (`enable_thinking: false`, 0.7 / top-k 20 / top-p
   0.8), same limit. The stage-8 cells are not reused: their limit differs.
2. Sample, train.
3. Evaluate the adapter, thinking.
4. Best of 8 for base and adapter at the thinking setting, chosen by the public tests
   (`nacre.select`), if Benny keeps it at gate A.
5. The token-limit curve: saved replies of base and adapter cut to 4,096, 8,192 and 16,384.

## 6. Comparisons and wording

Paired bootstrap over the 226 problems, 10,000 resamples, 95% interval. "Higher" needs the
interval above zero; "no difference" needs it inside ±3 points.

1. Gate B: base thinking minus base directly. **The arm goes on only when "higher".**
2. Adapter minus base. **"Self-distillation helps a small thinking model"** only when "higher".
3. Adapter minus base directly.
4. Best of 8, adapter minus base (if run).

Four intervals. Say so in the summary.

Counts, not tests: the share that closes its thinking, mean length, tokens per second, training
set size, the curve.

Readings:

- **Gate B not passed.** Even with room to finish, thinking does not beat answering directly
  on these problems; Qwen3-1.7B cannot stand for a small reasoning model here. Stop.
- **Adapter higher.** Type, not size, explains the 3B result. One run and one seed: a repeat
  with a second sampling seed comes before any claim. If the adapter also closes its thinking
  more often, the gain may come from shorter thinking under the limit; read the curve for that.
- **Adapter not higher.** Arm B decides what that means. Without arm B, write "not resolved".

## 7. Arm B: the positive control (only on Benny's word)

Qwen3-4B-Instruct-2507 through our pipeline, scored with the protocol of
`runs/2026-12-07-ssd-budget`: the 454 problems of August 2024 to May 2025, the paper's prompt, 1
sample, 12,288 tokens, base at 0.7 / top-k 20 / top-p 0.8 and the adapter at the setting the
released checkpoint was scored with (1.1 / top-k 20 / top-p 0.8). The released checkpoint's
+5.5 is the target.

Why a rented card: a 3,072-token training step of this model took 12.0 GiB on the local card
(`runs/2026-12-07-ssd-recipe-4b/predictions.md`), and its distilled replies average 6,444
tokens.

Before anything is rented, post: the card type and two fallbacks, the list price per hour and
where it comes from, the projected hours, and the self-termination timer. Use only the
credentials profile Benny names. Terminate, verify and sweep all regions at the end, and report
the cost from the bill or from list prices, saying which.

## 8. Decisions for Benny

1. The token limit for arm A, from gate A's projection.
2. Whether best of 8 runs in arm A, from its projected card time. At 32,768 tokens it is likely
   the largest step: 3,616 replies.
3. Whether arm B runs, and on which card. Only relevant if arm A shows no gain.

## 9. Stop conditions

Stop and report instead of going on if:

- Gate A's projection for steps 1 to 3 of section 5 passes 24 hours of card time.
- More than half of gate A's sampling replies are cut off at 32,768 tokens: the training set
  would be too small to read.
- A training step at the chosen limit does not fit in the card's memory.
- The desktop loses its share of the card, or a server crashes twice in one step.
- Gate B does not pass.

## 10. Outputs

- `runs/<date>-ssd-think-32k/`: `predictions.md`, `env.txt`, `harness/`, the cell directories,
  `summary.md` built by a script (extend `scripts/ssd_think_summary.py` rather than copy it).
- A dated section in `runs/2026-12-10-ssd-3b-record.md`: what ran, results against predictions,
  departures, faults, card time, and the correction from section 1.
- The `git add` and `git commit` commands.
