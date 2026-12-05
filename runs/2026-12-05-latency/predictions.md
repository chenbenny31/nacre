# Latency predictions

Written on 2026-12-04, while the test session was sampling and before any of its results
were read. Not edited afterwards.

## Questions

1. How long does one user wait for an answer under S0, S1, S2 and S3, with one query in
   flight at a time? This is ℓ(S) of design §8.2.
2. After how many queries is the wait of preparing the distilled model paid back, for the
   three pairs of design §10.1? Is that number larger than the one in GPU-seconds, as the
   text of H2 in design §1 expects?

Nothing here is a registered test. The verdict on H2 is the one in GPU-seconds, from the
test session.

## Conditions

- Code and values at the commit tagged `frozen`. Run with
  `make latency SESSION=runs/2026-12-05-latency`, then
  `make latency-summary SESSION=runs/2026-12-05-latency TEST=runs/2026-12-04-eval-test`.
- The 100 problems of `data/splits/lcb_latency.json` (25 easy, 31 medium, 44 hard), seed 1.
- The server command of the test session, with the three adapters attached. Each of the two
  models answers once before anything is timed.
- One query at a time. For 8 samples the wait holds the public tests of the candidates, run
  with 12 workers and the 6-second timeout, and the choice.
- The test session has ended, so nothing else loads the CPU. The desktop shares the machine.
- The replies are not scored on hidden tests. Pass rates for the break-even are those of
  the test session, all 226 problems and 3 seeds.

## Departures from the design

- **Order.** Design §11 has four jobs, one per strategy. Here the four strategies answer a
  problem one after another, and the order turns through four arrangements in which each
  strategy holds each position once and answers before each other strategy twice. Reason:
  one round of the timing repeat was slower across its jobs for a cause that was not found;
  a slow spell would otherwise fall on one strategy.
- What that costs: a strategy that follows its own model on a problem finds the prompt in
  the server's prefix cache, which a user's new question would not. This happens on half of
  each strategy's problems. The summary gives cache hits and time to first token by where
  the query stood.

## Comparisons and readings

- ℓ(S) is the mean wait; the median and the 95th percentile are reported beside it.
- N* in waiting time for t against u is C_wall / (a(t) ℓ(u) / a(u) − ℓ(t)), with C_wall the
  1,322 GPU-seconds and 458 s of filtering in `configs/frozen.yaml`. No finite N* when the
  denominator is not positive. Its interval resamples the test problems; waits stay fixed.
- This is the wait of someone who prepares the model. Someone who is given the adapter has
  nothing to pay back; for them only ℓ(S) / a(S) compares.
- Ratios of mean waits have an interval from resampling the 100 problems, paired.
- If the prefix cache saves more than 5% of a strategy's mean wait, the break-even is not
  read from this session until that is dealt with.
- Queries whose server counters could not be read, and preemptions, are named.

## Expected

The only basis is two rehearsals on 12 older problems with a stand-in adapter, which are
not measurements: S0 took 1.7 s, S2 1.9 s, and the 8-sample strategies 3.2 to 4.5 s.

- ℓ(S0) is 1.6 to 2.4 s. ℓ(S2) is 5% to 20% above it: the adapter is applied at run time.
  The server's mean time between tokens is 8 to 10 ms for the base model and 9.5 to 11.5 ms
  with the adapter.
- ℓ(S1) and ℓ(S3) are 3.5 to 6.5 s, 2 to 3 times the single-sample wait. Their 95th
  percentile is 10 to 25 s: a reply that runs to 2,000 tokens, or a candidate that times
  out on a public test, sets it. The public tests add 0.2 to 1.5 s to the mean.
- **Against the design.** The text of H2 expects N* in GPU-seconds to be the smaller one. I
  expect the opposite for S2 against S1: a query saves about a second of waiting but only
  about a tenth of a GPU-second, because at full load the GPU serves many queries at once.
  N* in waiting time is 800 to 4,000 queries, below the one in GPU-seconds. Seven chances
  in ten.
- S2 against S0 has no finite N* in waiting time: S2 waits longer per query, and its gain in
  pass rate is small. S3 against S1: no finite N* in most resamples.
- A query that follows its own model finds about 90% of its prompt tokens in the cache and
  gets its first token 20 to 40 ms sooner, under 2% of any mean wait. A single-sample query
  that is first on a problem, or follows the other model, finds none.
- No preemption, no unread counter. The session takes 20 to 35 minutes.
