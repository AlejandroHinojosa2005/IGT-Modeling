# Paper 3, changing NOVA again: Ping Pong (predictions)

Written December 4, 2026, before any result for either candidate below has been seen. The plan, the choice rule and
the scripts that fit and score the candidates were committed first (`notes/paper3_notes.md`, "Ping Pong: the plan";
`scripts/68_pingpong.R`, `68b_pingpong_cv.R`, `68c_pingpong_score.R`, `kodiak/pingpong.sh`; commit 9be8319).
Registered on OSF as the third addendum to paper 3's registration (<https://doi.org/10.17605/OSF.IO/H3DSB>), after
HKAR9 (<https://doi.org/10.17605/OSF.IO/HKAR9>) and KVMXS (<https://doi.org/10.17605/OSF.IO/KVMXS>). Nothing
registered in them changes.

Unlike the habit addendum, this one is registered before the build sample is fit, so the choice between the two
candidates is registered too, not only the test.

## Why

NOVA + habit is the model HKAR9 chose and KVMXS tested. Comparing its held-out predictions with what people chose
(`rnn/switch_targets.py`, `output/rnn/read/switch_targets.txt`, December 4) left two misses that hold in both samples:

- **People rarely go back to the deck they just left.** After choosing deck X and then switching to Y, people went back
  to X less often than NOVA + habit predicts: 1,984 times against 2,185.5 expected in Horstmann (ratio 0.91), 4,539
  against 5,409.3 in the replication sample (0.84), and below 1 in each of its eight studies (0.78 to 0.98). After a
  loss on X the ratio was 0.73 to 0.75 in Horstmann and 0.70 to 0.71 in the replication sample.
- **Runs build.** After two or more choices of the same deck in a row, people stayed more than predicted: runs of 2–3,
  .576 stayed against .548 predicted (Horstmann) and .553 against .525 (replication); runs of 16 or more, .942 against
  .917 and .954 against .932.

NOVA's perseverance is a trace that resets at each choice and fades within a trial or two; its weight is negative in
most people (alternation). That form predicts ping-pong between two decks. People do not play it. Habit counts all
choices and does not see a run. The networks agree that something is left: the 50-unit teacher still beats NOVA + habit
in the replication sample (+921.5, z 5.09), though not in Horstmann (−297.8, z −2.78), and most of its edge there is in
where people go when they switch.

## The candidates

Both take NOVA's perseverance out and put a choice trace in its place, keeping habit. Both have NOVA + habit's nine
parameters: the trace's rate ρ and weight β_T take the places of perseverance's K and β_P.

V_j(t) = EV_j(t) + β_F EF_j(t) + β_T T_j(t) + β_H H_j(t)

EV, EF and H update exactly as in NOVA + habit. After each choice of deck j:

1. **Choice kernel** (`nova_kernel`; Wilson & Collins, 2019): every trace fades, T ← (1 − ρ) T, then T_j ← T_j + ρ. A
   deck's trace builds toward 1 over a run and fades toward 0 once the deck is left. The textbook form.
2. **Ping Pong** (`nova_pingpong`): the same, except that when the choice switches away from deck k, k's trace first
   changes sign, T_k ← −T_k. What pulled toward the deck while on it now pushes away from going back, as strongly as
   the run built it, and fades at the same rate. Our own construct.

ρ is limited to 0 to 1 and β_T to −10 to 10. A single kernel cannot give both misses: with a positive weight it builds
runs but also pulls people back to the deck they just left; with a negative weight, the reverse. The sign change is
what is being tested. Script 68 checks, whenever it is loaded, that with β_T = 0 both give NOVA + habit without
perseverance exactly, and that both traces match a sequence worked out by hand.

Dropped before fitting, with reasons (`notes/paper3_notes.md`): a loss sensitivity that fades over the session
(overlaps with runs; described below instead), a starting value that does not fade until a deck is tried (about 2% of
choices), a bonus for neighbouring decks (replication sample only, some studies, probably the task's layout), and
deck A's stickiness (no mechanism).

## The build: choosing between the candidates (replication sample, N = 438)

Both candidates are fit with a group prior in the same ten folds as NOVA + habit (script 68b, as script 66b fit
NOVA + habit): each person starts from their NOVA + habit fit for that fold, with ρ = 0.5 and β_T = 0; starting prior
sd 1 for both on the unbounded scale; rounds until the largest change in the group prior is below 0.01, at most 30.

The choice rule (script 68c), each comparison a difference in held-out log-likelihood as below:

- a candidate helps if it beats NOVA + habit (script 66b's fits) on held-out choices, z > 1.645;
- if both help, Ping Pong is chosen only if it also beats the choice kernel, z > 1.645; otherwise the choice kernel,
  so the sign change has to earn its place;
- if one helps, it is chosen;
- if neither helps, NOVA + habit is not changed, T3 is not run, and that is reported.

## Predictions

Each test is a difference in held-out log-likelihood, summed over participants; SE = standard deviation of the
per-participant differences × √n; z = difference / SE; one-sided at α = .05 (H3DSB's rule).

| | Prediction | Met if |
|---|---|---|
| T3 | In Ahn et al. (2014; the 125 people kept under KVMXS's rules), the candidate chosen on the build sample beats NOVA + habit with a group prior (KVMXS's fits, script 66b) on held-out choices | z > 1.645 |

Fitting on Ahn's data exactly as on the build sample (script 68b, Ahn's ten folds, starting from each person's
NOVA + habit fit for that fold). Both candidates are fit; only the chosen one is tested, the other is described.
Nothing is tuned on Ahn's data.

## Checks on simulated data (set before they are run)

As for habit (HKAR9's R1–R3), with the chosen candidate: two simulated samples of 438 people, one per build-sample
participant, choices drawn trial by trial and outcomes drawn from the outcomes seen on the chosen deck in that
participant's study, with fixed seeds; each fit as on the build sample.

| | Check | Passes if |
|---|---|---|
| P1 | Simulated from the chosen candidate (build fits): it beats NOVA + habit on held-out choices | z > 1.645 |
| P2 | Same sample: each person's recovered ρ and β_T (fold 1) against the values that simulated them | Spearman ρ ≥ .5 for each, and the recovered group means within 25% of the simulated ones |
| P3 | Simulated from NOVA + habit (build fits): the chosen candidate does not beat NOVA + habit | z ≤ 1.645 |

If P3 fails, a T3 win could come from the fitting procedure rather than from people, and T3 is reported with that
caveat. If P1 or P2 fails, ρ and β_T are not interpreted person by person.

## Described, not tested

- The build table in full: both candidates against NOVA + habit and NOVA, Ping Pong against the kernel, the group means
  of ρ and β_T in each fold, rounds to settle.
- The misses the trace was built for, before and after, in the build sample and in Ahn's data: going back to the deck
  just left (by the outcomes on both decks), staying by run length, and staying after a loss by third of the session
  (whether the trace also removes the "losses lose their grip" miss, or a fading loss sensitivity is still needed).
- The groups in Ahn's data: each person's held-out gain of the chosen candidate over NOVA + habit, by group (controls,
  amphetamine, heroin), and users against controls. Described, because the groups are small; a registered test of a
  group difference belongs in paper 4, on new clinical data, as planned for habit.
- Horstmann: fit as Ahn's data and described. Its switch and stay patterns were looked at on December 4.

## What was known before

- Both samples' switch and stay patterns and the network readings above (`output/rnn/read/`, December 4).
- A code test of script 68b on the first 12 build-sample participants, Ping Pong, fold 1, 3 rounds (December 4). It
  printed those 12 people's group means (ρ 0.70, β_T −0.04); no held-out score was computed or looked at, and nothing
  else has been fit.
- In Ahn's data, KVMXS's results: T2 (NOVA + habit against NOVA, z 1.87), S1 and S2. Its switch and stay patterns have
  not been looked at, and neither candidate has been fit to it.
- No simulation of either candidate has been run.

## How to run

On Kodiak, after `bash kodiak/pull.sh`: the build, then (once the build is scored) Ahn's data.

```
qsub kodiak/pingpong.sh
qsub -v DATA=ahn2014 kodiak/pingpong.sh
```

On the Mac, after copying `output/pooled/cv/<data>/nova_kernel_fold*.rds` and `nova_pingpong_fold*.rds` back:

```
Rscript scripts/68c_pingpong_score.R replication438 > output/pooled/pingpong_replication438.txt
Rscript scripts/68c_pingpong_score.R ahn2014 <chosen model> > output/pooled/pingpong_ahn2014.txt
```

The scripts for P1–P3 and the described comparisons are not written yet; each will be committed before it is run.
Any change to the scripts or these predictions after registration will be reported as a deviation.
