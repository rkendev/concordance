# Measurement contract: status

**The contract is not frozen. `CLAIMS.md` is deliberately absent from this
repository.**

T001 measured what section 2 of the contract depends on. The numbers came back
usable, and in doing so they showed that section 2 is underspecified in ways
that a transcription cannot settle. Writing the contract now would freeze a
guess. This file records what is established, what is open, and what has to be
decided before anything is frozen.

## Freeze candidate

| item | value |
| --- | --- |
| candidate commit | `e8c1b7e08a2f8d6739b5ef6664542938e639c39f` |
| corpus | BEIR FiQA |
| archive sha256 | `32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02` |
| documents archived | 57,638 |
| documents indexed | 57,600 |
| distinct test queries | 648 |
| test judgements | 1,706 |

`e8c1b7e` is the tree the numbers below were produced from. Commits after it
record status and do not change the measurement, so it remains the candidate
freeze point rather than whatever `main` happens to be.

## Established by T001

Postgres 16.14, pgvector 0.8.2, HNSW `m=16` `ef_construction=64`, parallel
maintenance workers off, `maintenance_work_mem` 512MB, one embedding cache read
by all three builds. Full detail in `FINDINGS.md`.

| comparison | nDCG@10 delta | top-10 changed |
| --- | --- | --- |
| A vs A, null control, both ef | 0.000000 | 0 / 648 |
| A vs B, randomness alone, ef 200 | -0.000974 | 2 / 648 |
| A vs B, ef 40 | -0.001539 | 34 / 648 |
| A vs C, insertion order, ef 200 | -0.004463 | 46 / 648 |
| A vs C, ef 40 | -0.001393 | 195 / 648 |

Three builds produced three structurally distinct graphs, including the two
built from byte-identical heap order.

## Why section 2 cannot be written yet

### 1. "Clean rebuild" is never defined, and the definition decides the gate

Section 2 sets the threshold at three standard deviations of rebuild-to-rebuild
variance without saying what a rebuild holds fixed. That is now the load-bearing
question rather than a wording detail.

Taking the single A-vs-B pair as a two-sample difference gives
`sigma = 0.000974 / sqrt(2) = 0.000689`, so `3 sigma = 0.00207`. Insertion-order
variance at 0.004463 is **2.2 times that**. Other readings of the same one pair
put it at 1.5x or 1.7x:

| sigma estimated as | 3 sigma | A vs C relative to it |
| --- | --- | --- |
| the delta itself | 0.002921 | 1.53x |
| delta / sqrt(2) | 0.002065 | 2.16x |
| delta / 1.128 (range, n=2) | 0.002590 | 1.72x |

Every reading puts ordinary reindex variance above the threshold. So if a clean
rebuild permits insertion order to change, the gate fires on routine reindexes.
If it requires insertion order to be pinned, the gate is meaningful and pinning
becomes a hard operational requirement of the pipeline. That is a design
decision about what the system guarantees, and it is not derivable from the
measurement.

### 2. The threshold has to be two-part

Aggregate delta and churn count rank the same pair of results in opposite
orders:

| A vs C | aggregate delta | churn |
| --- | --- | --- |
| ef_search 200 | 0.004463 | 46 / 648 |
| ef_search 40 | 0.001393 | 195 / 648 |

The aggregate says 200 is the worse case. The churn says 40 is, by four times.
Either metric alone gets one of these backwards, so the threshold needs both an
aggregate delta bound and a churn bound, and a rule for what happens when only
one trips.

### 3. The threshold has to name an `ef_search`

Churn between the two identically-ordered builds is 2 of 648 at `ef_search` 200
and 34 of 648 at 40, a factor of seventeen. A wider beam explores past the
places where graphs disagree and hides construction differences. 40 is the
pgvector default, so it is what an unconfigured deployment runs. A number
calibrated at one setting does not transfer to the other, and the contract has
to state which one it means.

### 4. The gate watches the dense arm

The lexical arm read exactly zero in every comparison, as it must, since it
cannot be affected by HNSW construction. Fusing it in damps the signal: A vs B
at `ef_search` 200 moves the dense arm by 0.000974 and the hybrid by 0.000665,
so hybrid understates by a third. The contract should name the dense arm, or
name both and gate on the dense one.

### 5. Per-query and small-slice gating is ruled out

The whole A-vs-B aggregate delta comes from **one query**. Query `106` moved by
0.6309 of nDCG@10 and no other query moved at all; `-0.6309 / 648 = -0.000974`,
which is the entire figure. Largest single-query swing across all comparisons
was the full 1.0000, a query going from perfect to nothing.

The aggregate is stable because few queries move. The ones that move, move all
the way. Any gate reading per-query scores, or a slice small enough for one
query to matter, fires on rebuild noise.

### 6. Seed 1 is dead as designed

The encoder truncates 2,417 documents of 57,600 at 512 tokens, 94.5% of them in
length band d9, where 39.7% of the band is cut. Text past the cut never reaches
the encoder and is absent from the vector.

Seed 1, chunk overlap removed above p90, targets d9. p90 is 270 words, the lower
edge of the truncated band. The seeded corruption would never be indexed and
would measure as exactly zero effect, which reads as "the gate did not fire"
when the truth is "there was nothing to fire on". It needs redesigning, moving
below d9, or a longer-context model.

### 7. No calibration has run

Everything above rests on a single pair per comparison. One pair is not a
standard deviation, and in the A-vs-B case it is one pair resting on one moved
query. The twenty-rebuild calibration has not been run. No threshold should be
written from `n=1`.

## T002 scope

1. Pin insertion order, and decide whether pinning it is a guarantee the
   pipeline makes or a condition the gate assumes.
2. Replace `plainto_tsquery` with `websearch_to_tsquery`. The current
   conjunctive matching returns nothing for 421 of 648 queries (65.0%), which is
   the main reason the lexical arm scores 0.0512 and why hybrid scores below
   dense alone.
3. Run the twenty-rebuild calibration and derive a real sigma.
4. Redesign seed 1 so the corruption lands somewhere the index can see.

Only then does section 2 get written, and only then does `CLAIMS.md` enter the
repository.
