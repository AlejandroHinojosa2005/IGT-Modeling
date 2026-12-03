# Paper 3, changing NOVA: NOVA + habit (predictions)

Written December 2, 2026, after the build sample was scored and before NOVA + habit has been fit to Horstmann or to
any outside data; extended the same evening (T1b, the checks on simulated data, more described comparisons), still
before anything was fit to Horstmann. Committed together with the build results (`output/pooled/nova_variants_replication438.txt`,
`output/pooled/habit_vs_chaser_replication438.txt`, `output/pooled/cv/replication438/nova_*_fold*.rds`) and the scripts
that fit and score the model (`scripts/66_nova_variants.R`, `66b_nova_variants_cv.R`, `66c_nova_variants_score.R`,
`66d_habit_vs_chaser.R`, `kodiak/nova_variants.sh`).
Registered on OSF as an addendum to paper 3's registration (<https://doi.org/10.17605/OSF.IO/H3DSB>). Nothing
registered in H3DSB changes: this is follow-up work on its results, registered before it is tested.

## Why

In H3DSB's tests, the student networks beat NOVA with a group prior in the replication sample (N1: +277.6, SE 148.0,
z 1.87) and picked up people staying with a deck after a loss more than NOVA expects (N4). Script 65 showed where NOVA
misses (`output/rnn/nova_misses_replication438.txt`): it under-predicts staying after losses, most after deck B's large
loss, and the miss grows over the session; in the last third it under-predicts staying after every outcome. The plan
was set before any new model was fit (`notes/paper3_notes.md`, "The plan for changing NOVA", commit 34d8bfc, and
"Fitting the candidates", commit c75bb99): build on the replication sample, choose by a rule fixed in advance, then
test on Horstmann and on outside data.

## The build (replication sample, N = 438)

Two candidate changes, each giving back NOVA when its weight is 0, fit with a group prior in the same ten folds as
NOVA (script 54): a habit trace, and a "loss chaser" (an extra pull to stay with a deck right after a net loss on it).
Held-out log-likelihood, summed over participants:

| Model | Parameters | Held-out log-likelihood | Against NOVA | z | Better for |
|---|---|---|---|---|---|
| NOVA (script 54) | 8 | −43,745.4 | | | |
| NOVA refit the same way as the changes | 8 | −43,767.4 | −22.1 (SE 22.0) | −1.00 | 208 of 438 |
| NOVA + habit | 9 | −43,618.5 | +126.8 (SE 39.9) | 3.18 | 223 of 438 |
| NOVA + loss chaser | 9 | −43,747.6 | −2.3 (SE 31.3) | −0.07 | 209 of 438 |
| NOVA + both | 10 | −43,598.5 | +146.8 (SE 47.0) | 3.12 | 235 of 438 |

The choice rule: habit helps (z 3.18 > 1.645); the loss chaser does not (z −0.07). The combination is considered only
when both single changes help, so it was not considered, and **NOVA + habit is chosen**. Habit's weight was positive in
every fold (group mean 1.29 to 1.42). The loss chaser's weight was also positive in every fold (0.40 to 0.49), but it
did not improve held-out prediction. NOVA + both was 20.0 above NOVA + habit; under the rule this was not tested.
Every build fit settled before the 30-round limit (at most 21 rounds).

After the choice, script 66d looked at why the loss chaser failed, on the build sample only. It did what it was built
for: after deck B's large loss, people stayed with the deck on 28.6% of choices; NOVA predicted 24.5%, NOVA + loss
chaser 26.9%, NOVA + habit 23.8%. But it cost as much after gains, 83% of choices (−51.7 there, against +49.5 after
losses). Habit gained mostly after gains (+87.9 of its +126.8), on deck B and late in the session, where the student
networks also gained most; on the same held-out choices it recovers 46% of their edge over NOVA (+126.8 of +277.6).
The loss chaser on top of habit: +20.0, SE 26.7, z 0.75. The effect of a loss on staying also changes over the
session: early (trials 2–34) people stayed after a small loss less often than NOVA predicts (.224 vs .255), late
(trials 68–100) more often (.316 vs .262). None of this is part of the tests below.

## The model

NOVA (script 50's hybrid; its eight parameters, equations and limits unchanged) with one more term in the value of each
deck j on trial t:

V_j(t) = EV_j(t) + β_F EF_j(t) + β_P PS_j(t) + β_H H_j(t),

H_j(t) = (the number of trials before t on which deck j was chosen) / 100.

H starts at 0, grows by 1/100 each time deck j is chosen, and does not fade within the session. β_H is limited to −10
to 10; β_H = 0 gives back NOVA exactly. Nine parameters.

## Predictions

Each test is a difference in held-out log-likelihood, summed over participants; SE = standard deviation of the
per-participant differences × √n; z = difference / SE. Each prediction is directional, so each test is one-sided at
α = .05 (H3DSB's rule).

| | Prediction | Met if |
|---|---|---|
| T1 | In Horstmann (N = 162), NOVA + habit beats NOVA with a group prior (script 54's fits) on held-out choices | z > 1.645 |
| T1b | In Horstmann, the shrinkage mix of nine with NOVA + habit added beats the same mix with NOVA (group prior) added, on held-out choices | z > 1.645 |
| T2 | In each outside IGT data set, NOVA + habit beats NOVA with a group prior on held-out choices | z > 1.645 |

T1 fitting, exactly as on the build sample: script 66b, Horstmann's ten folds (script 54's), each person starting
from their pooled NOVA fit for that fold with β_H = 0; starting prior for β_H mean 0, sd 1 on the unbounded scale;
rounds until the largest change in the group prior is below 0.01, at most 30. Nothing is tuned on Horstmann.

T1b: the mix of nine is H3DSB's (the eight models fit to each participant, script 46, and NOVA fit to each
participant), made as in script 64: stacking of held-out predictions, weights never fit on the fold being scored,
shrinkage λ chosen for each fold on the other nine. A tenth member is added to it: either NOVA with a group prior
(script 54) or NOVA + habit with a group prior (T1's fits), and the two mixes are compared. This asks whether habit
adds something the stack does not already carry.

T2: outside data sets (never analyzed by us, outside the many-labs pool) will be named in a further dated addendum
before any of them is fit, with any fitting detail a different number of trials or payoff scheme needs. First
candidate: Chávez-Sánchez et al. (2026; 59 people, 200 choices). T2 matters most; T1 is the fallback if good outside
data cannot be found.

## Checks on simulated data (set before they are run)

A new parameter should be recoverable, and should not win when it is absent. Two simulated samples of 438 people, one
per build-sample participant: choices drawn trial by trial from the model with that participant's fold-1 fit, each
outcome drawn from the outcomes observed on the chosen deck in that participant's own study (as in scripts 02–06),
with fixed seeds. Each sample is fit with NOVA (as script 54) and NOVA + habit (as script 66b) in the same ten folds,
and scored as in script 66c.

| | Check | Passes if |
|---|---|---|
| R1 | Simulated from NOVA + habit (build fits): NOVA + habit beats NOVA on held-out choices | z > 1.645 |
| R2 | Same sample: each person's recovered β_H (fold 1) against the β_H that simulated them | Spearman ρ ≥ .5, and the recovered group mean within 25% of the simulated one |
| R3 | Simulated from NOVA (script 54's fits): NOVA + habit does not beat NOVA | z ≤ 1.645, and the recovered group mean of β_H within ±0.25 of 0 |

Also reported: the correlation between recovered β_H and β_P (habit against NOVA's short-term perseverance). If R3
fails, a T1 win could come from the fitting procedure rather than from people, and T1 is reported with that caveat. If
R1 or R2 fails, β_H is not interpreted person by person.

## Described, not tested

- β_H's group mean in each fold; NOVA + habit against NOVA refit the same way (fit beside it as a baseline); script
  66d's tables on Horstmann, for NOVA and NOVA + habit.
- The stack, further: in both samples, the mix of ten (the nine and the student networks) with NOVA + habit added
  against the same mix with NOVA added, and the students' shared weight in each. If the students' weight falls when
  habit is in the mix, habit has taken over part of what only the networks carried. In the replication sample, T1b's
  comparison too (the build sample, so described).
- Centaur: NOVA + habit's forward predictions (refit after every choice under the other sample's group prior, as
  script 57 did for NOVA; the replication participants need Horstmann's habit fit, so after T1) on the 104
  participants Centaur never trained on (17 Horstmann, 47 replication, 40 from Maia's study), against Centaur, NOVA
  and the mixes, as in paper 2: how much of the gap to Centaur habit closes.
- The loss flip within person: for each person with at least three losses in both trials 2–34 and trials 68–100,
  NOVA's miss on staying after a loss (share stayed minus predicted) in the late third minus the early third; the
  mean across people, its SE and z, and how many people show a rise; the same with NOVA + habit. In the build sample
  now, in Horstmann after T1. Described, because the pattern was seen in both samples' totals before this was written.

## What was known before

- Horstmann: no new model has been fit to it. NOVA's misses in Horstmann were looked at on December 2 (script 65,
  `output/rnn/nova_misses_horstmann.txt`), including that people there also grow stickier over the session than NOVA
  predicts (last third), one of the patterns habit was built for. So T1 is not blind to that pattern; T2 will be.
- In Horstmann the student networks did not beat NOVA (N1: −327.8, SE 89.0, z −3.68), and NOVA's stay predictions were
  close on average after gains and losses.
- No simulation of NOVA + habit has been run.
- The build results above.

## How to run

On Kodiak, after `git pull`:

```
qsub -v DATA=horstmann -J 0-19 kodiak/nova_variants.sh
```

Then on the Mac (K = your Kodiak login):

```
rsync -av --include='nova_*_fold*.rds' --exclude='*' "$K:IGT-Modeling-2/output/pooled/cv/horstmann/" output/pooled/cv/horstmann/
Rscript scripts/66c_nova_variants_score.R horstmann > output/pooled/nova_variants_horstmann.txt
Rscript scripts/66d_habit_vs_chaser.R horstmann > output/pooled/habit_vs_chaser_horstmann.txt
```

The scripts for T1b, the checks on simulated data and the described comparisons are not written yet; each will be
committed before it is run, and its commit reported. Any change to the scripts or these predictions after the commit
will be reported as a deviation.
