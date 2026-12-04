# Paper 3, outside data: T2 and the new Seldon (predictions)

Written December 3, 2026, before the outside data were downloaded. Committed together with the code that trains the
networks on them (`rnn/run_outside.py`, `kodiak/rnn_outside.sh`, `kodiak/rnn_outside_submit.sh`). To be registered on
OSF as a further addendum to paper 3's registration (<https://doi.org/10.17605/OSF.IO/H3DSB>), naming the outside data
for T2 as the first addendum (<https://doi.org/10.17605/OSF.IO/HKAR9>) promised. Nothing registered in H3DSB or HKAR9
changes. T2 is HKAR9's test, run here on the data named below; S1 and S2 are new.

## Why

- **T2 (habit).** In HKAR9, NOVA + habit beat NOVA with a group prior in Horstmann by a small margin (T1: +41.5, SE 24.6,
  z 1.69, met), but adding it to the mix of nine did not help (T1b: +1.1, z 0.16, not met). On simulated data habit
  did not win when it was absent (R3 passed), but its weight could not be recovered person by person (R1 and R2
  failed), so β_H is not interpreted person by person. T2 asks whether habit's gain holds in people we have never
  analyzed.
- **S1 and S2 (the new Seldon).** In H3DSB, adding the student networks to the mix of nine (paper 2's eight models and
  NOVA, each fit to each participant) beat the mix of nine in both samples (N3: Horstmann +281.4, z 10.09;
  replication +1158.5, z 18.39). Exploratory follow-ups, not registered (`scripts/66j_lean_stack.R`,
  `output/pooled/lean_stack_*.txt`): a mix of NOVA and the networks alone also beat the mix of nine in both samples
  (Horstmann +152.8, z 3.42; replication +845.0, z 9.47). Both were found in the 600 people the models and networks
  were built on. Here they are tested on another lab's people, another version of the task, and two groups with a
  history of substance dependence.

## The data

Ahn, W.-Y., Vasilev, G., Lee, S.-H., Busemeyer, J. R., Kruschke, J. K., Bechara, A., & Vassileva, J. (2014).
Decision-making in stimulant and opiate addicts in protracted abstinence: Evidence from computational modeling with pure
users. *Frontiers in Psychology*. <https://doi.org/10.3389/fpsyg.2014.00849>. Trial-by-trial choices:
<https://figshare.com/articles/dataset/IGT_raw_data_Ahn_et_al_2014_Frontiers_in_Psychology/1101324>.

From its methods (the only part of the study read before this was written): 129 people (48 healthy controls, 38
amphetamine users and 43 heroin users in protracted abstinence); up to 100 trials each; a modified IGT based on
Bechara et al. (2001), in dollars, in which the decks change from block to block of 10 cards (decks A and B lose more
each block, decks C and D gain more), with losses on 50% of deck A and C cards and 10% of deck B and D cards. The study
is not in the many-labs pool. We have never downloaded or fit these data; the project's lab notebook listed them as
a future direction.

**Why this sample, and not Chávez-Sánchez et al. (2026), HKAR9's first candidate.** Each data set can be new only once.
Chávez-Sánchez et al.'s 59 people made 200 choices each, with EEG recorded at the same time. It is kept unseen for
paper 4, where a session twice as long is the best test we have of whether choices sharpen with experience, and for
later EEG work. Ahn et al.'s sample has 100 trials, like every sample so far, so every model and network runs on it
unchanged, and it answers a limitation paper 2 names (every participant was healthy).

## What is done to the data before any fit

The files are downloaded into `data-raw/` (never pushed). A loading script reads them into the pool's format
(participants × 100 trials of choices 1–4, wins, and losses as negative numbers, in dollars, with each participant's
group), adds the sample to `scripts/43_prereg_data.R` as `"ahn2014"`, and writes `output/rnn/real_ahn2014.csv` for the
networks. Before that script is committed, the only things looked at are the file layout, the number of people per
group, the number of trials per person, and missing or impossible values; the script prints these counts. Rules:

- Kept: everyone with 100 valid choices (a deck 1–4 and its outcomes on every trial). Anyone else is left out and
  reported. If more than 10% of people would be left out this way, nothing is fit: a dated note on how to handle
  shorter sessions is committed first.
- If two records repeat each other trial for trial (as two did in the pool), the second is left out and reported.
- No other exclusions. Decks A–D are 1–4. Outcomes stay in dollars, losses negative (negated if the files store them
  as positive numbers); the models use outcome / 100, as for the pool.
- Everyone kept is one sample: one group prior per model, one shared mix. The three groups are described separately,
  never fit separately.

## Fitting

As for the pool, with nothing tuned on these data:

- Folds: fold f holds out trials f, f + 10, …, f + 90; trial 1 is never held out; held-out outcomes still update the
  models; only held-out choices are scored.
- The eight models and NOVA fit to each participant: scripts 45, 46 and 50b, same settings and seeds (paper 2).
- NOVA with a group prior: script 54. NOVA + habit with a group prior: script 66b, exactly as for T1 (each person
  starting from their pooled NOVA fit for the fold with β_H = 0; starting prior for β_H mean 0, sd 1 on the unbounded
  scale; rounds until the largest change in the group prior is below 0.01, at most 30). The group priors come from
  this sample's training trials only.
- The networks (`rnn/run_outside.py`):
  - **Pretraining on the 600.** The teacher's network (a plain 50-unit GRU, without person codes) is trained on
    trials 2–100 of all 600 people of Horstmann and the replication sample, with a fifth of them held back to stop
    training, three starts, the best kept. Training settings as for every network in H3DSB.
  - **Each round.** The teacher starts from the pretrained network and keeps training on this sample's training
    choices, stopped on their validation fold. The pretrained network is the first one measured on the validation
    choices, so if this sample's choices never improve it, it is kept.
  - **The students.** Unchanged from H3DSB: every student type for every participant, matched to the round's teacher
    on that participant's training choices; the type with the best validation choices is scored.
  - **Why pretrain.** With less data the networks did worse: the teacher lost to NOVA with a group prior in Horstmann
    (162 people; −256.3, z −2.38) and beat it in replication (438; +1048.3, z 5.83). This sample has 129. The sample's
    own choices still train the teacher, since its task version and its people differ from the pool's.
  - **Changes from H3DSB's protocol.** The pretraining. One run per round instead of three starts: every sequence is
    trained in one batch, so starts from the same pretrained weights would be identical. No person codes: in H3DSB's
    20 rounds the teacher with codes lost every time (validation loss higher by .019 to .064 per choice), and a
    pretrained network has no codes for new people.
  - **Seeds**, fixed in `rnn/run_outside.py` before the data are downloaded: set_seed 13 for the rounds; pretraining
    13 × 100,000 + 95,000 + the start; the held-back fifth of the 600 drawn with seed 13 × 1,000 + 5.

## Predictions

As in H3DSB and HKAR9: each test is a difference in held-out log-likelihood summed over participants; SE = standard
deviation of the per-participant differences × √n; z = difference / SE. Each prediction is directional and judged on
its own, one-sided at α = .05.

| | Prediction | Met if |
|---|---|---|
| T2 | NOVA + habit (group prior) beats NOVA with a group prior (script 54) on held-out choices | z > 1.645 |
| S1 | The shrinkage mix of ten (the eight models, NOVA and the students) beats the shrinkage mix of nine (the eight models and NOVA) | z > 1.645 |
| S2 | The shrinkage mix of NOVA and the students alone beats the shrinkage mix of nine | z > 1.645 |

The mixes are made as in script 64: stacking of held-out predictions (`loo::stacking_weights`), weights never fit on
the fold being scored, the shrinkage λ chosen for each fold on the other nine folds; NOVA in the mixes is NOVA fit to
each participant, as in H3DSB. If stacking weights cannot be fit for one person and fold, that person and fold use the
shared weights, and the number of times is reported.

How the results will be read:

- S1 not met: the networks' gain does not carry to another lab's people and task version, at least when they are
  trained mostly on other people.
- S1 met and S2 not met: the two-member mix was specific to the pool; the full mix of ten is still needed.
- T2 not met: habit's gain did not appear in new people. With 129 people this test has less power than T1 had (z 1.69
  with 162), so a miss is weak evidence against habit and will be reported that way.

## Described, not tested

- Each test within each group (controls, amphetamine, heroin), and the groups' mean held-out probability of the choice
  made under each predictor.
- The networks: the pretrained network alone (no training on this sample) and the teacher, each against NOVA with a
  group prior; in how many rounds the teacher kept the pretrained weights; the student types chosen.
- The mixes: the shared weights and λ chosen in each; the mix of ten with NOVA + habit added against the same mix with
  NOVA (group prior) added, as T1b; the mix of four from `scripts/66j_lean_stack.R` (NOVA, the students, VSE-split, the
  ORL variant + α).
- NOVA + habit against NOVA refit the same way (script 66b's nova_refit), and β_H's group mean in each fold.

## What was known before

- From this study: its methods (sample, task version, payoffs) and abstract, read December 3 to plan this addendum.
  Nothing at the level of choices.
- From the pool: everything in H3DSB's and HKAR9's results, and the exploratory follow-ups in `notes/paper3_notes.md`
  (scripts 66g–66l), including the two-member mix behind S2, seen in both samples before this was written.
- The decks in this version change over blocks, as in the pool's payoff scheme 3, which three studies in the 600 used
  (Kjome, Premkumar, Wood). The networks were pretrained on those along with the rest.

## How to run

1. After registration: download the files into `data-raw/ahn2014/`.
2. Write the loading script (`scripts/67_outside_data.R`), look only at what is listed above, and commit it with the
   counts it prints.
3. On Kodiak: the model fits for `ahn2014` (scripts 45, 50b, 54 and 66b) and the networks
   (`bash kodiak/rnn_outside_submit.sh ahn2014`).
4. Write the scoring script for T2, S1, S2 and the described results (`scripts/67b_outside_score.R`), commit it, then
   run it.

Each script is committed before it is run, and its commit reported. Any change to the scripts or these predictions
after their commit will be reported as a deviation.
