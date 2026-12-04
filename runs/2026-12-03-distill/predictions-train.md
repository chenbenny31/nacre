# Training predictions

Written on 2026-12-03 after the data of this session was filtered and before any training.
Not edited afterwards.

## Question

Design §7.3: train one adapter on the filtered set (`distilled`, for S2 and S3) and one on
the matched control (`ctrl`, for A1). How long does each take (T_train), and does each run
look sound?

## Conditions

- Code at commit `4c38428` plus the changes in `train-harness.patch` in this directory, run
  with `make train SESSION=runs/2026-12-03-distill`.
- 1,592 examples each, 2 epochs, one sequence per step with 16 accumulated, gradient
  checkpointing, learning rate 1e-4 with 3% warm-up and a cosine, weight decay 0, clipping
  at 1.0, seed 42. No hyperparameter is searched.
- The desktop shares the GPU. Nothing else runs on it.
- Whether the distilled model is kept is not decided here: that is the dev check of
  design §7.4, in its own session.

## Comparisons, thresholds and readings

| Quantity | Threshold | Reading |
| --- | --- | --- |
| Examples left out for exceeding 2,048 tokens | 0 | Any: the filter's length rule and the training tokenizer disagree; find out why before using the adapter. |
| Mean loss of the last tenth of the steps against the first tenth | lower | Not lower: the run did not learn; stop before the dev check. |
| T_train, peak memory | none | Descriptive; T_train enters the one-time cost. |

Two thresholds are read, for each of the two runs.

## Expected

- 199 optimizer steps per run. T_train is 20 to 45 minutes per run, and the two runs are
  within 15% of each other.
- Peak GPU memory allocated by training stays under 9 GB.
- The first-tenth loss is between 0.2 and 0.6 for both; the last-tenth loss is lower, and
  the control's is within 20% of the filtered set's.
- Two runs on the same data would not give the same adapter bytes: two rehearsals with the
  same data and seed already gave different hashes. The saved adapter is the record.
