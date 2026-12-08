# Notes for paper 3

Things to remember when writing paper 3 (registration: https://doi.org/10.17605/OSF.IO/H3DSB), in the order they
came up.

## The check on simulated players (before registration; November 29 - December 1, 2026)

Run on code commit 68671da; the NOVA refit and the scored check are in commit 5452124. All three controls passed and no
setting was changed (output/rnn/check_results.txt).

- PVL-Delta players: students closed 83.1% of the gap between guessing and the true model (.327; guessing .250; true
  model .345). Students minus refit PVL-Delta −953.5 (SE 95.0, z −10.0; refit .337). Best number of dynamical
  variables: 4 (deck-wise, one unit per deck, chosen in 8 of 10 rounds).
- NOVA players: closed 80.0% (.348 vs .378). Students minus refit NOVA −216.0 (SE 219.6, z −0.98; refit .350).
  Best number of dynamical variables: 4 (deck-wise one unit per deck, 6 of 10 rounds; two units per deck not worse,
  z −0.34).
- Random players: students minus guessing −25.6 (SE 7.7, z −3.32): nothing leaks from scored trials into training.
- Every student type ran the full 10,000 epochs (students of one type train together, each keeping its own best
  weights, and some network was always still improving); 9-17% of kept students were still improving at 9,800.
- The teacher stopped after about 400 epochs and used person codes in only 2 of 30 rounds (random players). Students
  beat their teacher on both model sets (.327 vs .323; .348 vs .342).

## Running on the real choices (December 1-2, 2026)

- Runners written after registration and committed before the full runs (scripts/63, rnn/run_real.py,
  rnn/run_forward.py, kodiak/rnn_real*.sh), with the training code unchanged. Real-data seeds: set_seed 11 (Horstmann)
  and 12 (replication438). Disclosed in the README: before that commit, the real choices were used once, in a 30-epoch
  test of rnn/run_real.py on Horstmann's round 1 in the cloud workspace; the output was deleted without being scored.
- Replication sample as registered: N = 438 (the second copy of each repeated record left out: Kjome 2/17, Wood
  298/299).
- Kodiak: each round split into a teacher job, one job per student type (220), and an assembly step; the forward
  protocol as 24 jobs. The first submission failed in its first second on every job (libpython3.14.so.1.0 not found:
  the job script did not load Kodiak's Python module, which the setup used); fixed in commit 2437ea2 by loading the
  module in kodiak/rnn_real.sh and kodiak/rnn_check.sh, and resubmitted (jobs 301000-301004). Nothing had been saved by
  the failed run.
- Speed: forward networks stopped early (plain1: 2,718 epochs, 1.5 min). The slowest student jobs (plain12, plain20 on
  replication438) took about 35-40 min each. Everything ran overnight. Scoring (scripts/64) took about 2 minutes on
  the Mac (9 cores), not the 15-30 I had guessed.
- Scoring check: scripts/64 remakes paper 2's shrinkage mix of the eight models and matched script 46 exactly
  (largest difference in a participant's total: 0) in both samples.

## Results of the registered tests (output/rnn/real_results.txt, December 2, 2026)

| | Prediction | Horstmann (162) | Replication (438) | Verdict |
|---|---|---|---|---|
| N1 | students beat NOVA with a group prior | −327.8, SE 89.0, z −3.68 (67 of 162) | +277.6, SE 148.0, z 1.87 (227 of 438) | not met (needs both) |
| N2 | students beat the shrinkage mix of nine | −697.2, SE 86.2, z −8.08 | −798.0, SE 153.2, z −5.21 | not met |
| N3 | the mix of ten beats the mix of nine | +281.4, SE 27.9, z 10.09 (125 of 162) | +1158.5, SE 63.0, z 18.39 (350 of 438) | met |
| N4 | loss-stay index, both samples pooled | +176.4, SE 21.6, z 8.17 (281 of 482; 118 left out) | | met |
| N5 | forward network beats NOVA forward | +479.2, SE 110.8, z 4.33 (99 of 162) | +323.1, SE 179.3, z 1.80 (246 of 438) | met |

Conclusions by the registered rules: the networks hold something none of the nine models do (N3); the gap lies in how
people treat losses on a deck they stay with (N4), where Centaur beat the models in paper 2; the missing structure is
shared across people (N5); but a tiny network cannot beat NOVA on 80 training choices per person (N1), nor the mix (N2).

## What else the results show (for Results and Discussion)

- The networks are the mix's largest member: mix-of-ten shared weights, students .306 (Horstmann) and .471
  (replication), NOVA .312 and .210, VSE-split .170 and .127, variant + α .129 and .101. They are right where the
  models are wrong.
- Lambda (the personal share) was 0.7 in nearly every fold for both mixes, as in paper 2.
- Probability given to the choice made (geometric mean, averaged over participants): Horstmann students .375, teacher
  .377, NOVA (group prior) .382, NOVA alone .373, ORL + α (group prior) .377, mix of nine .391, mix of ten .398.
  Replication: students .384, teacher .392, NOVA (group prior) .383, NOVA alone .375, ORL + α (group prior) .379,
  mix of nine .392, mix of ten .402.
- Sample size seems to matter: everything network-based did better in the larger sample. The teacher beat NOVA (group
  prior) in replication (+1048.3, SE 179.8, z 5.83) but not in Horstmann (−256.3, SE 107.8, z −2.38), and beat its own
  students in replication (z 6.56) but not clearly in Horstmann (z 1.10). Exploratory: with 162 people, the networks
  may lack data.
- Deck-wise networks win. Chosen type per round: Horstmann deckwise2 ×6, deckwise3 ×4; replication deckwise3 ×9, plain3
  ×1. Held fixed across rounds (robustness 2), only deckwise2 (z 1.87) and deckwise3 (z 3.00) beat NOVA, and only in
  the replication sample; every plain type lost in both samples (plain1 worst: z −12.25, −15.77). One shared update
  rule per deck is the right shape, as in the check.
- N5 and payoff scheme (robustness 5): the network trained on Horstmann (scheme 2 only) beat NOVA in the replication
  sample only for scheme 2 participants (+332.8, z 3.20, 110 of 168), not scheme 1 (−41.8, z −0.55) or scheme 3
  (+32.1, z 0.26). Part of what transfers is the payoff schedule, not only the people; say so plainly. Forward networks
  chosen: trained on replication438 → plain50 (held-back loss .9167; plain12 .9170 next); trained on Horstmann →
  deckwise3 (1.0239).
- Close calls: N1 replication (z 1.87) and N5 replication (z 1.80) only just clear 1.645.
- Robustness 1 removed nobody (no participant had a held-out fold below −100 under any predictor tested).
- Robustness 3 (shared mix in place of shrinkage): same verdicts (N2 not met, z −6.94/−3.48; N3 met, z 10.98/15.99).
- Robustness 4: students against NOVA fit to each person alone: Horstmann +126.9 (z 0.76), replication +1461.8
  (z 4.45); against ORL + α with a group prior: Horstmann −99.0 (z −1.04), replication +735.6 (z 4.66). The loss-stay
  index stays positive against both (z 3.48 and 5.98). The group prior is what makes NOVA hard to beat in Horstmann.
- By study (mean difference per participant, N1/N2/N5): positive N1 in most replication studies; negative in Kjome,
  Premkumar and Worthy (and Horstmann).

## Next: the exploratory part (registration Q25)

1. Read the networks: phase portraits of the deck-wise network with one unit per deck; dynamical regression for the
   diagonal and deck-wise networks; the same pictures for NOVA. Note that deckwise2/3, not deckwise1, beat NOVA, so
   one unit per deck is the clearest picture but not the whole one.
2. Whether NOVA under-predicts staying after any loss or only after deck B's rare large losses.
3. Predicted against observed deck rates in blocks of 20 trials (Lin et al., 2022 mispredicted decks A and B).
4. Students trained without a teacher; students against models carrying as many numbers; the comparison with Centaur
   on the 104 participants it never saw; the number of dynamical variables after which more stop helping.
5. Surgery on NOVA: a change suggested by what the networks show, built and chosen on Horstmann only, that gives back
   NOVA at one setting; registered in a dated addendum before it is fit to the replication sample; report every
   candidate tried.

Not registered: a Bayesian (Kalman-filter) learner. If added, it is exploratory and labeled post hoc.

## The plan for changing NOVA (set December 2, 2026, before any new model is fit)

- First look (December 2): scripts/65 on Horstmann (output/rnn/nova_misses_horstmann.txt). NOVA's stay predictions
  are close on average after gains (.522 observed vs .511), small losses (.207 vs .207) and deck B's large loss
  (.265 vs .261); its error does not grow with the size of the loss, so a loss-aversion λ does not fit. Specific misses:
  people stay on deck A more than NOVA predicts (after gains .463 vs .413; after small losses .209 vs .182) and leave
  deck D after its loss more (.204 vs .267); and they grow stickier over the session (last third, after losses .240 vs
  .215, after gains .538 vs .521). In Horstmann the students' edge on staying after a loss is about the same as after a
  gain, so N4's loss-stay signal comes mostly from the replication sample.
- Build on the replication sample (replication438; the "many labs" studies), where the networks' signal is.
- Lead hypothesis: a "loss chaser" parameter, an extra pull to stay with a deck after a net loss on it; 0 gives back
  NOVA. At most one or two rivals, suggested by the replication diagnosis; every candidate tried is reported.
- Register the chosen model and its predictions in a dated addendum (OSF, with a git commit) before it is fit to any
  test data.
- Test 1: Horstmann (162). Disclosure: NOVA's misses in Horstmann were seen on December 2 (the first look above);
  no new model has been fit to Horstmann.
- Test 2: open IGT data sets outside the many-labs pool, never analyzed by us, listed in the addendum before testing;
  first candidate Chávez-Sánchez et al. (2026; 59 people, 200 choices, with EEG). Test 2 matters most; Test 1 is the
  fallback if good outside data cannot be found.

## What NOVA misses in the replication sample (scripts/65, December 2, 2026)

output/rnn/nova_misses_replication438.txt (the build sample). Observed share that stayed against NOVA's predicted
probability of staying (group prior, held-out), and the students' edge over NOVA on choices that stayed:

- After a gain .530 vs .518; after a small loss .270 vs .255; after a large loss (deck B's) .286 vs .245. The students'
  edge on stays: +.032, +.062 and +.264 per choice. This is N4's loss-stay signal: NOVA under-predicts staying after
  losses, most after deck B's large loss, and it does so in all three payoff schemes (after B's loss: +.044, +.046,
  +.035).
- It grows over the session. Early (trials 2-34) NOVA over-predicts staying after losses (small .224 vs .255); in the
  middle third it under-predicts after large losses (.297 vs .232); in the last third it under-predicts after every
  outcome: gains .580 vs .551, small losses .316 vs .262, large losses .321 vs .246. The same rise appeared in
  Horstmann (last third: gains .538 vs .521, losses .240 vs .215).
- Both samples: people stay on deck A after gains more than NOVA predicts (.415 vs .368 here; .463 vs .413 in
  Horstmann).
- Error by loss size is not monotonic (largest after the largest losses, +.041, and the smallest, +.026), so a
  loss-aversion λ is again not indicated.

Two candidate changes, each giving back NOVA at one setting:
1. Loss chaser: an extra pull to stay with a deck after a net loss on it.
2. Habit: a trace of how often each deck has been chosen, so that stickiness builds as people settle on
   decks (NOVA's perseverance fades after one or two trials and, with a negative weight, is alternation). This would
   also explain why the miss is largest on deck B, the deck chosen most, and why it grows over the session.

## Fitting the candidates (set December 2, 2026, before any of them is fit)

Code: scripts/66 (the models), 66b (pooled fits), 66c (scoring and the choice rule), kodiak/nova_variants.sh.
With V_j(t) = EV_j + betaF EF_j + betaP PS_j (NOVA):
- Habit: + betaH H_j(t), where H_j(t) = (the number of trials before t on which deck j was chosen) / 100: it starts
  at 0, grows by 1/100 with each choice of deck j and does not fade, so it builds as people settle on decks. (A running
  share of choices was considered first and dropped before fitting: it is largest right at the start.) 9 parameters.
- Loss chaser: + betaL L_j(t), where L_j(t) = 1 if deck j was chosen on trial t-1 and its net outcome was below 0.
  9 parameters.
- Both: 10 parameters. betaH = betaL = 0 gives back NOVA exactly (checked in script 66). Limits -10 to 10.
Fitting: as script 54 fit NOVA (group prior, empirical Bayes, the same ten folds), on replication438 only; every
variant starts from each person's pooled NOVA fit with the new parameters at 0 (starting prior sd 1 on the unbounded
scale). NOVA itself is refit the same way ("nova_refit") as a baseline.
The choice rule (scripts/66c): a variant helps if it beats NOVA with a group prior (script 54's fits) on held-out
choices, z > 1.645. If both single variants help, the combination is chosen only if it also beats the better single
one, z > 1.645; otherwise the single variant with the larger z. If neither helps, NOVA is not changed. Every result is
reported. The chosen model then goes into the addendum, before it is fit to Horstmann or to outside data.

## Result of the choice rule (December 2, 2026)

output/pooled/nova_variants_replication438.txt (build sample, 438 people, held-out log-likelihood against NOVA with a
group prior, script 54's fits):

- NOVA + habit: +126.8 (SE 39.9, z 3.18, better for 223 of 438). Against NOVA refit the same way: +148.9, z 4.76.
- NOVA + loss chaser: −2.3 (SE 31.3, z −0.07). Against the refit: +19.8, z 0.76. No help.
- NOVA + both: +146.8 (SE 47.0, z 3.12). Not considered by the rule (the loss chaser alone did not help); 20.0 above
  habit alone, untested.
- NOVA refit: −22.1 (z −1.00) against script 54's NOVA, so the two NOVA baselines agree within noise.
- CHOSEN: NOVA + habit (9 parameters). β_H's group mean 1.29 to 1.42 across the ten folds, very stable. β_L was
  positive in every fold (0.40 to 0.49; 0.58 to 0.70 beside habit) but did not improve prediction.
- Size, honestly: the mean probability of the choice made goes from .3829 to .3841, about 0.003 nats per held-out
  choice. Small per choice, consistent across folds and people.
- For scale: the students beat the same NOVA fits by +277.6 on exactly the same held-out choices (N1; script 66d
  confirms the totals), so habit alone recovers 46% of the networks' edge with one parameter.
- Every fit settled well before the 30-round limit (at most 21 rounds).
- My guess, checked and wrong (script 66d, output/pooled/habit_vs_chaser_replication438.txt): I guessed habit would
  carry the "stay after a loss" miss and so leave the loss chaser nothing to do. It does not. They do different jobs.
  - The loss chaser does what it was built for. After deck B's large loss: stayed .286; NOVA .245; chaser .269
    (closes about 60% of the miss); habit .238 (no help). After small losses it slightly overshoots (.278 vs .270).
  - But the refit pays for it after gains (83% of choices), predicting less staying there (.514 vs NOVA's .518):
    +49.5 after losses, -51.7 after gains, net -2.3. It fails the rule not because it is wrong but because it cancels.
  - Habit gains mostly after gains (+87.9 of +126.8), most on deck B (+36.7) and late in the session (+50.1): the same
    places the students gained most (B after gains +345; late gains +269). Across people the two gains correlate
    r .20 (Spearman .24).
  - The chaser on top of habit: +20.0, SE 26.7, z 0.75 (positive after losses, slightly negative after gains).
- The bigger finding: a loss's effect on staying reverses over the session. Early (trials 2-34) people stay after a
  small loss LESS than NOVA predicts (.224 vs .255); late (68-100) MORE (.316 vs .262; after B's large loss .321 vs
  .246). A constant loss chaser cannot follow a pull that changes sign: it overshoots early (.276) and falls short
  late. One reading: losses lose their grip with practice, the signature of habit in Dickinson's sense (behavior that
  stops tracking outcomes), of which the count-habit catches only the stickiness half. Another: who is on which deck
  changes over the session. Check within person before leaning on the first reading.
- For the paper and paper 4: if it holds within people, early choices follow outcomes (the trace fed outcomes) and
  late choices follow past choices (the trace fed choices): the same rule fed two inputs, with the weight shifting
  over the session ("The equation at the limit"). Not a fast/slow (Kahneman) story: both traces are fast and
  automatic, and the IGT has no deliberation in it (that framing was considered and cut, December 2). A model in
  which control shifts from value to habit with experience (Miller, Shenhav & Ludvig, 2019, have this kind of
  arbitration) is the natural next candidate. Build it on the replication sample and register it before testing; it
  cannot be "tested" on Horstmann, whose stickier last third has already been seen.
- Decision (December 2): paper 3 reports the flip in its exploratory results (outline: "Losses Lose Their Grip Over the
  Session") and touches on where it could lead in Future Directions ("From Outcomes to Habit Within a
  Session"). The tests go in paper 4 (paper 4 plan, "Losses lose their grip": within-person check, a shifting-control
  model, the DisRNNs, the compulsivity dimension).
- Habit and perseverance, one trace (December 2): NOVA's perseverance and habit are one choice trace,
  C_j(t+1) = d C_j(t) + s 1[deck j chosen on trial t], at two settings: fast forgetting (d = 1/(1 + K)) and usually a
  negative weight (alternation, which paper 2 showed is VSE's exploration bonus); no forgetting (d = 1, s = 1/100) and a
  positive weight (habit). For the paper: "Same equation, two time scales, opposite pulls" and "alternation in the short
  run, habit in the long run" (outline: Discussion).
- Signs of the two weights, replication438 fold-1 fits (rows betaP, columns betaH): -/- 33, -/+ 193, +/- 62, +/+ 150.
  Habit positive for 343 of 438; opposite signs for 255 (58%); the largest group (193) alternates short-term and
  settles long-term. Shrunken estimates: signs near zero mean little; count people clearly away from zero before
  quoting this in the paper. So the quip fits most people, not everyone (212 persevere short-term).
- Power-law forgetting, to try in paper 4 (paper 4 plan, "The equation at the limit"): one choice memory that fades fast
  at first but never quite to zero (Anderson & Schooler, 1991) in place of K, betaP and betaH. The sign table argues
  against it as a full replacement (one weight, one sign); test it against alternation + habit across tasks, and a
  variant with power-law habit (slow but fading) in place of the count.
- The loss chaser is ruled out (choice rule, z -0.07; on top of habit z 0.75) and does not come back in paper 3. What
  stays open is the flip it exposed: that is the shifting-control model in paper 4 (outcomes losing their grip), not a
  loss chaser.
- What habit is: β_H × (choices of the deck so far / 100). A deck chosen 50 times gets +0.68 on the logit scale over a
  deck never chosen. NOVA's perseverance is a choice trace that fades in a trial or two; habit is one that never
  fades. Together, a choice kernel on two time scales. Paper 4 thread: Miller, Shenhav & Ludvig (2019), "Habits
  without values", use a delta rule on choices (a habit with its own learning rate). Ours is that rule's slow limit.
  Not part of the registered tests.
- Next: addendum predictions/paper3_habit.md (T1 Horstmann, T2 outside data, named in a later addendum), committed
  with the build results, filed on OSF, then Horstmann on Kodiak (qsub -v DATA=horstmann -J 0-19 kodiak/nova_variants.sh).

## The addendum HKAR9 and the scripts that run it (December 3, 2026)

- Registered as https://doi.org/10.17605/OSF.IO/HKAR9 (open-ended registration started from scratch, with
  predictions/paper3_habit.md attached; its text is commit 81f3acf). Submitted late on December 2, approved December 3.
  The first attempt, registered from the paper 3 project, failed on OSF ("errors copying files to the registration");
  registering from scratch avoided copying the project. The repository copy of predictions/paper3_habit.md is left
  exactly as registered.
- T1 submitted on Kodiak on December 3 at 09:29 (array 301686, 20 jobs: NOVA refit and NOVA + habit on Horstmann).
- Scripts written after the registration and before any of them was run:
  - scripts/66e_recovery.R, kodiak/recovery.sh, kodiak/recovery_submit.sh: R1-R3. Details the addendum left open,
    fixed here before running: NOVA on simulated people starts everyone at the build fit's group mean for the same
    fold, with that fit's prior as the starting prior (script 54 starts from unpooled fits, which simulated people do
    not have); R2's and R3's group means are fold 1's, on the parameter's own scale; the "simulated" group mean is the
    build fit's own. Fits save a checkpoint every round, so Kodiak's 12-hour limit only pauses them.
  - scripts/66g_habit_stack.R: T1b (Horstmann) and the described stack comparisons (both samples). Copies script 64's
    mixing code unchanged and checks its mixes of nine and ten against script 64's.
  - scripts/66h_flip_within.R: the loss flip within person (build sample now, Horstmann after T1).
  - scripts/57 and 57b: a nova_habit option for the Centaur comparison (57b's "habit" saves under its own name, so the
    earlier comparisons are unchanged). Replication participants need Horstmann's habit fits (after T1).

## Results of the HKAR9 tests and checks (December 3, 2026)

- T1 (Horstmann): MET, a close call. NOVA + habit - NOVA +41.5, SE 24.6, z 1.69, better for 85 of 162 (against the
  refit +30.3, z 1.50). Habit's group mean positive in every fold (1.46 to 1.77). Every fit settled (at most 27 rounds).
  output/pooled/nova_variants_horstmann.txt
- T1b (Horstmann): NOT MET. Mix of nine + habit - mix of nine + NOVA (group prior): +1.1, SE 7.3, z 0.16. Described:
  the shared mixes z 2.72; the replication sample +27.0, z 2.06 (shared z 3.59). output/pooled/habit_stack_*.txt
- The networks' weight in the mix of ten did not fall when habit was added: Horstmann .306 (no addition), .279 (NOVA
  added), .292 (habit added); replication .471, .313, .376. The pooled members get little weight (at most .035) next
  to NOVA fit person by person. Adding a near-duplicate member hurts the personal weights: in replication, the mix of
  ten with pooled NOVA added was worse than without it (-126.7, z -8.05; lambda moved from 0.7 to 0.8).
- R1 FAILS (simulated with habit: +19.5, SE 21.2, z 0.92). R2 FAILS on the group mean by 0.007 (1.027 against at least
  1.034; Spearman .556 passes). R3 PASSES (simulated without habit: z -2.21, habit's group mean 0.002).
  Registered consequences: T1 stands without the caveat about the fitting procedure (R3 passed); habit's weight is
  not interpreted person by person (R1, R2 failed). So the sign table and the person counts behind "alternation in
  the short run, habit in the long run" do not go in the paper as person-level claims; state it about the group.
  Recovered group means of beta_H sit at 1.0-1.1 in every fold against 1.38 simulated: habit is understated by about a
  quarter, so the real estimates are conservative. NOVA's own parameters recover at Spearman .31 (alpha) to .94 (betaP).
  output/pooled/recovery_checks.txt
- The loss flip within person (described): in the build sample, NOVA's miss on staying after a loss rises from the
  first third to the last within the same people: +0.090, SE 0.015, z 5.87, rising for 61% of 387 people; with habit
  +0.080, z 5.22. After gains +0.034, z 3.55. Horstmann: +0.043, z 1.67 (54% of 127); with habit +0.033. So the flip is
  people changing over the session, not who sits on which deck, and habit barely touches it: the case for the paper 4
  model in which control moves from outcomes to habit. output/pooled/flip_within_*.txt
- The R1 puzzle: real people give habit bigger gains (+126.8 build, +41.5 Horstmann) than people simulated from NOVA +
  habit itself (+19.5). Exploratory follow-up, no fitting: scripts/66i_habit_ppc.R (fixed decks? too little habit in
  the model? too little variety between simulated people?).

## The R1 puzzle, followed up (December 3, 2026; exploratory, no fitting)

output/pooled/habit_ppc_replication438.txt (scripts/66i_habit_ppc.R): real build-sample people against 20 samples
simulated from their own NOVA + habit fits and 20 from their NOVA fits.
- A. The decks: fixed card sequences in the scheme 1 and 3 studies (Kjome, Maia, Premkumar, Wood, Worthy: 270 of 438
  people; agreement 0.99-1.00); shuffled in the scheme 2 studies (SteingroverInPrep, Steingroever2011, Wetzels).
  Dealing the cards in order in the simulation fits early staying after gains better (.457 against real .464) but does
  not produce the late stickiness. Not the explanation.
- C. Variety between people: simulated people differ as much as real ones (spread of the top-deck share in the last
  block .223 against .220; of the stay rate .255 against .250). Not the explanation.
- B. The model makes too little change over the session. Real people stay LESS early and MORE late than people
  simulated from their own fits, after gains and after losses:
    stay after a gain: real .464, .547, .580 by third; simulated with habit .481, .541, .558
    stay after a loss: real .229, .273, .317; simulated with habit .212, .242, .266 (NOVA alone .223, .256, .259)
    mean run on one deck, trials 68-100: real 5.19; simulated with habit 4.39 [3.99, 4.86]
  They also settle on a top deck later (trials 21-40: real .485 against .521) but end at the same concentration.
  Returning to a favorite after leaving it matches (.661 against .654).
- Reading: real people explore early and exploit late more than NOVA (with or without habit) can produce. Habit gains
  more in real people than in simulated ones because in real data the count partly stands in for that change, and in
  data simulated from the model there is nothing for it to stand in for. This also fits the within-person flip.
- A general candidate (not tested): choices that grow more consistent with experience, like the trial-dependent
  sensitivity of the expectancy-valence model (theta(t) = (t/10)^c; Busemeyer & Stout, 2002). One parameter, gives back
  NOVA at c = 0, and not specific to the IGT. Rival to the shifting-control model (paper 4): growing consistency
  predicts sticking with the best-valued deck; shifting control predicts sticking with the most-chosen deck whatever
  its value. They can be pitted against each other. Any such model is built on the replication sample and registered
  before it is tested.

## A leaner Seldon (script 66j; exploratory, not registered; Dec 3)

Question: how far can the mix of ten (the eight, NOVA fit per person, the students) be trimmed? The ladder was fixed in
the build sample (replication438): drop the member with the smallest shared weight, refit, repeat. Order dropped: WSLS,
EEF, ORL, ORL + alpha, VSE, ORL variant, variant + alpha, VSE-split, NOVA (last one standing: the students). Horstmann's
choices played no part in the ladder, so Horstmann is the check. Script committed before running; not registered on
purpose (side question, and the idea came from seeing both samples' weights in the mix of ten).
output/pooled/lean_stack_{horstmann,replication438}.txt

| members | Horstmann vs ten | replication vs ten | Horstmann vs old Seldon (mix of nine) | replication vs old Seldon |
|---|---|---|---|---|
| 9 (no WSLS) | +10.7, z 2.15 | +19.6, z 2.25 | +292.0, z 10.6 | +1178.1, z 18.5 |
| 4 (NOVA, students, VSE-split, variant + alpha) | +0.5, z 0.04 | -70.2, z -3.49 | +281.8, z 8.9 | +1088.3, z 15.7 |
| 2 (NOVA, students) | -128.5, z -4.33 | -313.5, z -6.52 | +152.8, z 3.4 (105 of 162) | +845.0, z 9.5 (306 of 438) |
| 1 (students) | -978.5, z -14.4 | -1956.5, z -18.1 | -697.2, z -8.1 | -798.0, z -5.2 |

- Shared mixes (no personal weights): the four beat the ten in both samples (+10.3, z 2.29; +24.1, z 2.91). So the
  group does not need the six small members; some people do. With personal weights, the ten keep an edge in the larger,
  more mixed replication sample (eight studies), and not in Horstmann.
- NOVA + the networks alone beat the old Seldon (paper 2's nine) in both samples. Two members, one written from theory
  and one learned from data. The networks alone do not (N2).
- The gap from two members to one is the distance a single model has to close before Seldon can be a model and not a
  stacking protocol (the paper 4 target). The gap from two to ten (z -4.3, -6.5) is what the small members still add.
- The personal share fell as members were dropped: lambda .7 (ten), .6 (four), .3-.5 (two). A guess, not tested: the
  more each member already fits each person (NOVA per person, the networks), the less the personal weights have to do.
  If that holds, it is the path from protocol to model.
- Paper 2's five with the students (chosen in advance): vs ten -16.0, z -1.46 (Horstmann); -52.9, z -3.04
  (replication); shared mixes beat the ten (z 2.31, 2.86).
- The four with NOVA + habit (group prior) in place of NOVA: worse (-58.7, z -4.11; -118.1, z -5.15). This swaps two
  things at once, habit and the group prior, and paper 2 (Q3) already found group-prior fits hurt in the mix. So it
  says the mix wants NOVA fit per person; it says nothing new about habit.
- Geometric mean probability of the choice made: Horstmann ten .3977, four .3979, two .3949, students .3751, old Seldon
  .3909; replication ten .4021, four .4015, two .3990, students .3843, old Seldon .3924.

## Why the personal share fell (script 66k; exploratory; Dec 3)

The guess (written in the script before running): the better each member predicts each person, the less the personal
weights add. Test: all 165 mixes of two and three of the ten members; G = what the personal weights add (shrinkage mix
minus shared mix, per participant), Q = how good the members are, H = how much people differ in which member suits
them. The guess needed a negative coefficient for Q in G ~ Q + H + size.
output/pooled/lambda_test_{horstmann,replication438}.txt (and .rds with every mix)

- The guess failed. Q's coefficient was positive in both samples (Horstmann +0.97, 95% interval [-0.05, +6.36];
  replication +1.92, [+0.52, +5.98]). H's was positive in both, as the rival predicted.
- But the test was weak: Q and H were nearly the same axis (Spearman -0.91 and -0.93 in Horstmann, -0.79 and -0.77 in
  replication), because H as built (root mean square) is dominated by VSE's few collapsed folds. The raw correlation of
  G with Q also flipped sign between samples (-0.29 Horstmann, +0.26 replication, pairs). A better H would be robust
  (ranks, or the share of people whose best member differs from the group's).
- What the lists show instead (looked at after the fact, a new guess): two good members can still leave a lot for the
  personal weights (NOVA + variant + alpha: G .307 and .281, lambda .6). What keeps them low is the networks paired with
  one ORL-type model (NOVA + students G .091 and .181, lambda .34 and .46; variant + alpha + students .109). Swapping the
  students in for NOVA lowered G in the reference pairs in both samples (VSE-split + NOVA .354 vs VSE-split + students
  .258; .209 vs .171). WSLS mixes are also low (WSLS gets little weight, so nothing to personalize).
- New guess: the networks are shared across people but adapt to each person through their running state, so they
  already do part of what the personal weights do. If so, the path from protocol to model is a member that personalizes
  itself, not just a better member. Next check: G ~ which members are in the mix + size, from the saved .rds (no new
  mixing).

## Do the networks do the personal weights' job? (script 66l; exploratory; Dec 3)

Second guess (written before running): the networks adapt to each person through their running state, so they already
do part of what the personal weights do. Check: matched swaps over the same 165 mixes (36 matched mixes per swap).
output/pooled/network_swap_{horstmann,replication438}.txt

- The guess failed. The networks in place of NOVA, the variant + alpha and ORL + alpha: Horstmann z -0.76, -0.35,
  -0.86; replication z +1.37, +1.12, +0.33 (the wrong way). The swaps among the three ORL-type models moved G about as
  much (z up to 1.83). Member effects: the networks -0.046 [-0.163, +0.082] (Horstmann), +0.054 [-0.028, +0.145]
  (replication). The pairs I read in 66k were a fluke.
- The one member that reliably leaves the personal weights less to do is WSLS (-0.150 and -0.128; it gets almost no
  weight, so there is nothing to personalize).
- The networks are the best single member for more people than any other (replication 35.6%, Horstmann 21.6%, tied
  with NOVA), and they differ more from the ORL-type models in whom they suit (spread .08) than those models differ from
  one another (.03-.06).
- Where this leaves the lambda pattern: the plainest account is probably right. Fewer members, fewer ways for a person
  to differ from the group, less for the personal weights to do. With the 66j result (the ten beat the four only with
  personal weights, in replication), the personal weights earn their keep by reaching for members the group ignores,
  for the few people who need them. A single model has no personal weights, so whatever those people need has to live
  in its own parameters or state. That is the paper 4 target, without a mechanism claimed here.
- Two guesses, both failed, both reported.
- Correction (Dec 3, evening): the 66l guess (and its script header) described the students as shared across people,
  adapting through their running state. Wrong: the students are fit to each person (taught by a shared teacher); the
  shared network is the teacher. The guess failed either way.
- Lead: the teacher, one network shared by everyone, matched the old Seldon in replication (.392 vs .392; it beat NOVA
  with a group prior, z 5.83) but not in Horstmann (.377 vs .391; less data). Not yet checked: whether it used its
  person codes on the real data. If it did not, one learner with different histories matched a personalized mix of
  nine models, which bears on the learner-types question (paper 2) and on Seldon becoming a model.

## New data (Dec 3)

T2 in HKAR9 already promises outside data, named in a dated addendum before any is fit. Candidates found:
- Chavez-Sanchez, Torres-Ramos, Roman-Godinez & Salido-Ruiz (2026), Scientific Data: 59 students, 200 choices (two
  blocks of 100), Bechara 1994 rewards, decisions, wins, losses and reaction times per trial, with EEG. Mendeley Data,
  https://doi.org/10.17632/2pw2m39yct.1 (license to check on the Mendeley page).
- Ahn et al. (2014), Frontiers in Psychology: 129 people (48 controls, 38 amphetamine, 43 heroin, in protracted
  abstinence), 100 trials, a Bechara 2001-style version with escalating losses, in dollars. Figshare 1101324.
- Ligneul (2019) used the many-labs pool, so it is not new. The many-labs pool and Psych-101's IGT overlap ours.

## The teacher's person codes (checked Dec 3, from the saved rounds)

Each round's teacher was trained twice: with and without a code for each person (8 learned numbers fed in on every
trial, so the network can treat people differently beyond their history), and the one with the lower validation loss
was used. The coded teacher lost in all 20 rounds (10 Horstmann, 10 replication): validation loss higher by .019 to
.038 per choice in Horstmann (mean .030) and .037 to .064 in replication (mean .047), and it stopped earlier on average
(358 against 429 epochs in Horstmann, 414 against 462 in replication), the sign of a network fitting the codes to noise. So every teacher used was one network
with nothing about the person but their history of choices and outcomes, and in replication it matched the old Seldon
(.392 vs .392).
- What it does not show: that people do not differ. The codes had nothing holding them back (no shrinkage, unlike the
  personal weights, which needed a 30% pull toward the group), and 80 training choices per person are few to learn 8
  numbers from. The fair reading: free person codes cost more than they gave; history alone went far.
- For paper 4: give the person codes a bottleneck (shrink them toward zero, as the DisRNN does its latents), so a code
  is used only when it pays for itself. That is the learner-types question asked properly.
- For the outside data: no person codes (they never won, and new people have none in a pretrained network).

## Questions paper 3 hands to paper 4 (Dec 3)

Set before any DisRNN is trained; each to be registered with its own pass rule.
1. Learner types. A DisRNN with a code for each person, the code shrunk toward zero: is the code used, and if so, do
   people fall into clusters (types), spread along a few dimensions (styles), or barely differ (one learner with
   different histories)? The unshrunk codes lost all 20 rounds (above).
2. Sharpening. Does one latent change slowly with experience, making choices more consistent late (explore early,
   exploit late)? The posterior predictive checks showed NOVA + habit cannot produce how much real people do this.
3. The choice trace at two time scales. Does one latent (or a pair) carry the choice trace, pulling away in the short
   run (alternation; VSE's exploration bonus = ORL's perseverance with a negative weight) and toward in the long run
   (habit)? Paper 3 found both at group level only.
4. Losses. Where the networks beat the models (N4: staying with a deck after a loss), and whether loss frequency and
   loss size are carried apart, as ORL's expected-frequency term assumes, or as one net outcome, as NOVA does.
5. Switching. Paper 2's switching model beat the fixed mix only with choices in their real order, and simulations of
   switchers gave smaller gains than the real data. Does a DisRNN latent jump between a few states (strategy
   switching), or drift smoothly (which would also favor switching over a fixed blend)? This is the mechanism behind
   Seldon's third part.
6. The bar. A single model counts as Seldon becoming a model only if it matches NOVA + the networks (the two-member
   mix) on held-out choices, and the mix of ten for the strong version.
Not added: a separate habit question (folded into 3), a payoff-scheme question (a robustness check, not a question).

## The outside-data addendum registered (Dec 4)

predictions/paper3_outside.md (commit b16f1f8) registered on OSF as the second addendum to H3DSB:
https://doi.org/10.17605/OSF.IO/KVMXS ("Addendum to H3DSB: outside data, habit and the new Seldon (December 4,
2026)"). Data named: Ahn et al. (2014), Figshare rawData.zip (https://doi.org/10.6084/m9.figshare.1101324): one text
file per group (IGTdata_healthy_control.txt, IGTdata_amphetamine.txt, IGTdata_heroin.txt) and a ReadMe. Downloaded only
after registration.
Checked on the registration page: registered Dec 4, 2026 at 9:16 am (Central); foreknowledge answered "data exist
but the authors have not observed them"; predictions/paper3_outside.md attached. The files were downloaded and
unzipped into data-raw/ahn2014/ at 9:21-9:22 am, after registration; before the loader, only ReadMe.txt and each
file's first line (the column names) and line count were read.

## KVMXS results: Ahn et al. (2014), 125 people (Dec 4)

Loader: 129 people, 4 left out for short sessions (94-97 trials; 3.1%), none repeated; kept 125 (47 controls, 36
amphetamine, 42 heroin). Fits on Kodiak (all 140 + 10 + 30 files), networks pretrained on the 600 and trained on each
round's training choices (all 10 rounds improved on the pretrained network, best at epochs 18-40). All refit checks
about 1e-15; no person-fold fell back to the shared weights. output/outside/ahn2014_results.txt, ahn2014_networks.txt

| | Test | Result | Verdict |
|---|---|---|---|
| T2 | NOVA + habit vs NOVA (group priors) | +38.4, SE 20.5, z 1.87, better for 65 of 125 | met |
| S1 | mix of ten vs mix of nine | +340.1, SE 32.8, z 10.36, 109 of 125 | met |
| S2 | NOVA + networks vs mix of nine | +255.8, SE 46.0, z 5.57, 90 of 125 | met |

Described:
- S1 and S2 hold in every group (S1 z 6.47 controls, 5.01 amphetamine, 6.32 heroin; S2 z 2.94, 2.68, 4.20).
- Habit's gain sits in the two substance groups, not the controls: T2 within groups, controls -1.3 (z -0.10, 18 of
  47), amphetamine +21.5 (z 1.77), heroin +18.1 (z 1.65). Not tested and not registered; the group difference itself
  has no test yet. It fits the old idea that addiction shifts control from goals to habits (Everitt & Robbins), so it
  is worth a registered test in new clinical data, not a claim here. R1/R2 failed, so betaH is not read person by
  person; any test should compare held-out gains by group, not betaH.
- betaH group mean 2.2-2.7 by fold (Horstmann 1.5-1.8): positive, habit again.
- NOVA + habit vs NOVA refit the same way: +68.2, z 3.35. NOVA refit was worse than script 54's NOVA (z -2.24), so T2
  was tested against the stronger baseline.
- The mix of four (NOVA, networks, VSE-split, variant + alpha) matched the mix of ten (-5.5, z -0.60) and beat the mix
  of nine (z 9.19): the third sample where four is about as good as ten.
- Habit added to the mix of ten: +10.6, z 2.03 against NOVA (group prior) added, though both get shared weight 0; the
  gain comes through the personal weights. (In Horstmann, T1b with the mix of nine: z 0.16.)
- Networks: the teacher beat NOVA (group prior) (z 4.49), the students did too (z 2.03); the pretrained network alone
  did not (z 0.67); the teacher beat the pretrained network (z 6.86). The 600 gave a start; the sample's own choices
  mattered. The networks were the mix of ten's largest member (shared weight .455).
- Lambda again fell with fewer members: ten .6-.7, four .5-.6, two .4.
- Everything is harder to predict in this version: mix of ten .318 per choice (pool .398-.402), chance .25.

## Added to the paper 4 questions, and an open item for paper 3 (Dec 4)

7. Habit in addiction (from KVMXS, described only): habit's held-out gain over NOVA was in the substance users
   (amphetamine z 1.77, heroin z 1.65), not the controls (z -0.10). Paper 4 registers a test of the group difference on
   new clinical IGT data: per-person held-out gain of the habit model over the same model without it, users against
   controls (not betaH, which R1/R2 showed cannot be read person by person). Theory: addiction shifts control from
   goal-directed choice to habit (Everitt & Robbins, 2005). The DisRNN version of the same question: does a slow
   choice-trace latent carry more weight in users?

Open for paper 3, before writing it: reading the networks. H3DSB's exploratory plan (item 1 under "Next: the
exploratory part") listed phase portraits of the deck-wise network with one unit per deck, dynamical regression for the
diagonal and deck-wise networks, and the same pictures for NOVA. Not done yet: paper 3 so far used what the networks
predict (N1-N5, the mixes, where they beat NOVA), not what is inside them. No trained weights were saved (the rounds
keep only held-out predictions), so this needs one more training run that saves them: deckwise1 and deckwise2 trained
as one shared network on a sample, as rnn/run_forward.py does, small enough for the Mac.

Paper 5 (Dec 4): a graph network over the EEG electrodes (nodes = electrodes, edges = neighbors or measured
coupling) as the encoder that maps EEG onto the latents of a readable network fit to behavior. GNNs on EEG are common
(emotion, seizures, sleep; two surveys, 2023-2024); what looked less explored in a quick search is using a behavior-fit
interpretable network to define the state space EEG is decoded into. Needs a proper literature search before any
novelty claim. First data: Chavez-Sanchez et al. (2026), kept unseen.

## Reading the networks: the run (Dec 4)

rnn/read_networks.py retrains the forward networks H3DSB's plan names (deckwise1, deckwise2, diagonal4; one network
shared by everyone in a sample) with run_forward.py's code, seeds and settings (Kodiak, 4 threads, as the originals),
keeping every start's weights, and checks the reproduction against the saved predictions (0 = the same network). Then
it writes the update maps (h_next against h for a deck chosen or not, by outcome) and the dynamical regression (change
in a deck's centered logit against its logit, by input), for all three starts and both samples, so a finding has to
hold across starts and samples, not just in one run. If reproduction is not exact (different CPU on the node), that is
reported with the size of the difference. Note: these are the shared networks, not the per-person students in the mix.
Caution to address when writing: a 2025 commentary on Ji-An et al. argues that tiny networks can track a person's
quirks within a session and that students inherit this from teachers (bioRxiv 10.1101/2025.10.30.685524); the shared
networks are less exposed than the students.
Literature review for paper 5 (EEG decoding of behavior-fit latents): https://claude.ai/artifact/3eLwog6WJLkZTowE6CHfNu

## Paper 5 planning: EEG signals worth looking for in the IGT (Dec 4, ideas, not yet checked against the literature)

Each finding from papers 3-4 points at a signal. To check with a proper search before any of it is planned:
- Exploration / alternation, and the explore-early, exploit-late drift: frontal midline theta (reported to rise with
  uncertainty and exploratory choices in bandits; Cavanagh and colleagues). Prediction: pre-choice theta fades over the
  session as exploration fades.
- Losses losing their grip over the session (paper 3) and the N4 gap (staying after a loss): the feedback-locked
  response to losses (reward positivity; frontal theta on losses, Hoy et al. 2021). Prediction: within a person, the
  loss response shrinks across the session, most in those who keep choosing the deck.
- Habit against value at the moment of choice: value in pre-choice valuation signals (e.g. Giustiniani's
  decision-preceding negativity), habit in motor preparation (lateralized readiness, beta suppression). A guess.
- Feedback anticipation (stimulus-preceding negativity) as a readout of the network's uncertainty.
- MMN fits the IGT poorly (no repeated sensory standard); the P3 to feedback is in play (Giustiniani analyzed it).
Data plan: start with one or two datasets, then all three (Chavez-Sanchez, Giustiniani, Campbell & Cavanagh); keep the
two IGT sets unseen until the paper 5 registration.

## Paper 2 edit progress (Dec 4)
Alejandro has read through Results "Preregistered Predictions" and approved everything up to it. Next to go through:
"Switching Without Switching" onward.

## Reading the networks: results, and candidates after habit (December 4, 2026; exploratory)

Code (numpy only, runs anywhere): rnn/npload.py and rnn/rds.py (read .pt and .rds without torch or R),
rnn/read_common.py, rnn/read_candidates.py, rnn/edge_breakdown.py, rnn/switch_targets.py. Output in output/rnn/read/:
candidates.txt, edge_teacher.txt, edge_students.txt, switch_targets.txt.

- Reproduction: all six networks retrained on Kodiak matched the December 1 originals bit for bit (largest difference
  0; same epochs, held-back losses and kept starts). The numpy unrolls match the original forward predictions
  (largest difference 2e-05) and NOVA rebuilt in numpy matches the saved held-out log-probabilities (1e-15).
- The networks read here (deckwise1, deckwise2, diagonal4) predict worse than NOVA + habit: no network type beats
  NOVA + habit in Horstmann (per person or forward), and in the replication sample only the teacher (+921.5,
  z 5.09) and per-person deckwise3 (+313.4, z 2.15) do; students +150.7 (z 1.04). In Horstmann the teacher and the
  students both lose to NOVA + habit (-297.8, z -2.78; -369.3, z -4.22). So the small networks cannot show what
  NOVA + habit lacks: they know less.
- The commentary caution, met in practice: against NOVA with each person's own fit (not group means), most readout
  patterns are NOVA's own. Example: the learning rate seen in the logit falls with experience of a deck and over
  the session in every network, but per-person NOVA shows the same fall (it comes from who chooses which deck, not
  from a new rule). With group-mean NOVA as the reference this looked like a finding; it is not. Rule for the paper:
  a readout means something only next to the same measure on the cognitive model, person by person, on the same
  choices. Forgetting among unchosen decks and the cross-deck effects differed between starts (not reliable).
- Where NOVA + habit still misses (held-out probabilities against what people did; switch_targets.txt):
  1. Going back to the deck just left (X, Y, X): fewer than predicted in both samples and in all eight replication
     studies (ratio 0.91 Horstmann, 0.84 replication); after a loss on X, 0.75 and 0.71. NOVA's negative
     perseveration weight predicts ping-pong; people move on.
  2. Runs: once on a deck two or more times in a row, people stay more than predicted, in both samples (runs of 2-3:
     .576 vs .548 Horstmann, .553 vs .525 replication; 4-7 in replication .761 vs .711; 16+: .942 vs .917, .954 vs
     .932). NOVA's trace resets at each choice and habit counts all choices; neither grows with a run.
  3. Losses losing their grip, still there after habit, in both samples: stays after a loss over-predicted early
     (trials 2-34: .195 vs .220; .252 vs .284) and under-predicted late (68-100: .378 vs .331; .451 vs .404).
     Overlaps with 2 (late in the session people are in longer runs).
  4. Decks never chosen before are tried more than predicted (ratio 1.22 Horstmann, 1.11 replication): NOVA's start
     value Q0 fades with D even for decks not yet tried. Few choices, so little to gain.
  5. Replication sample only, and only in some studies (Wood 1.21, Steingroever in prep. 1.28, Kjome 1.18, Premkumar
     1.14; not Horstmann, Steingroever 2011, Wetzels, Worthy, Maia): switches to the neighbouring deck (A to B 1.24,
     C to D 1.14, D to C 1.10) more than predicted and far switches less (A to D 0.78, A to C 0.82). Most of the
     teacher's remaining edge sits here (+583 on A to B, +410 on C to D). Probably the task's layout and response
     (how decks are shown and clicked), not learning.
  6. Deck A stickier than predicted in both samples (after A's gains .463 vs .408 and .415 vs .368), first seen on
     December 2; no clear mechanism yet.
- Candidate parameters, each giving back NOVA + habit at 0 (none fit yet):
  (a) avoid the deck just left: a trace on the deck switched away from, with its own weight and decay (for 1);
  (b) a choice kernel that builds with a run (Wilson & Collins, 2019), in place of or beside NOVA's reset trace (for 2;
      a and b together read as "commit, then move on", close to patch leaving in foraging);
  (c) loss sensitivity that fades over the session or with experience of the deck (for 3);
  (d) a start value that does not fade until the deck is tried (for 4);
  (e) a neighbour bonus as a nuisance term (for 5), useful for the stack, not as a claim about learning.
- Test data: both samples have now been looked at for these patterns, so neither is a clean test. Ahn et al. (2014)
  has not been looked at for any of them (only the registered KVMXS tests were run on it): do not look at its switch
  patterns until any candidate is registered. Build on replication438 as with habit.

## Ping Pong: the plan (set December 4, 2026, before any of it is fit)

- Why: of NOVA + habit's misses (section above), two hold in both samples and point at one thing, how a choice keeps
  pulling on the next few: people rarely go back to the deck they just left, and they stay more the longer they have
  been on a deck. NOVA's perseverance (a trace that resets at each choice, fades fast, negative weight in most people)
  predicts ping-pong between two decks; people do not play it. Habit counts all choices and cannot see a run.
- Decision (Alejandro, December 4): replace NOVA's perseverance outright instead of adding terms on top. Habit stays
  (registered in HKAR9, held in KVMXS). The parameter count stays at nine.
- Candidates (scripts/68_pingpong.R), each with NOVA + habit's nine parameters, the trace's rate rho and weight betaT
  in place of perseverance's K and betaP:
  1. Choice kernel (Wilson & Collins, 2019): after each choice, every trace fades by (1 - rho) and the chosen deck's
     grows by rho. Builds over a run, fades once the deck is left. The textbook form.
  2. Ping Pong: the same, except that the deck just left changes sign: what pulled toward it while on it pushes away
     from going back, as strongly as the run built it, and fades at the same rate. Our own construct.
  A single kernel cannot give both patterns: with a positive weight it builds runs but also pulls back to the deck
  just left; with a negative weight the reverse. That is why the sign change is the thing being tested.
- Dropped before fitting, with reasons: fading loss sensitivity (overlaps with runs; whether a trace removes the miss
  is described instead), novelty that does not fade (about 2% of choices, too few to estimate per person), a neighbour
  bonus (replication sample only, some studies, probably the task layout), deck A (no mechanism).
- Fitting: script 68b on replication438 only, as script 66b fit NOVA + habit (group prior, same ten folds), starting
  from each person's NOVA + habit fit for that fold with rho = 0.5 and betaT = 0; starting prior sd 1 for both.
  Kodiak: qsub kodiak/pingpong.sh (20 jobs).
- Choice rule (script 68c): a candidate helps if it beats NOVA + habit (script 66b's fits) on held-out choices,
  z > 1.645. If both help, Ping Pong is chosen only if it also beats the kernel, z > 1.645; otherwise the kernel. If
  one helps, it is chosen. If neither helps, NOVA + habit is not changed, and that is reported.
- Then: the chosen model and its predictions go into predictions/paper3_pingpong.md (the third addendum to H3DSB),
  registered on OSF before anything is fit to Ahn et al. (2014). Ahn's switch and stay patterns stay unexamined
  until then. The name: Alejandro's ("NOVA plays ping-pong; people don't").
- Not now: Ping Pong without habit (eight parameters), if a slow trace could also do habit's job. Only after this.
- Later on December 4: register before the build rather than after it (predictions/paper3_pingpong.md, final), so the
  choice between the two candidates is registered as well as T3. Only fit so far: a code test of script 68b on 12
  build-sample people, Ping Pong, fold 1, 3 rounds; it printed their group means (rho 0.70, betaT -0.04) and no
  held-out score. The Kodiak build waits for the registration (if already submitted, its output is not opened
  until then).
- Registered December 5, 2026: https://doi.org/10.17605/OSF.IO/ETR4G (third addendum to H3DSB; the file attached is
  predictions/paper3_pingpong.md at commit f1fec35, which stays as registered). The Kodiak build (kodiak/pingpong.sh,
  replication438, 20 jobs) was submitted after the registration.
- December 5, the first Kodiak submission of the build (job 303452) did not run any fit: Kodiak's job environment
  already sets DATA (to /data/hinojosas), so kodiak/pingpong.sh's default (DATA=${DATA:-replication438}) never applied
  and every job stopped at the log redirect, before R started. Nothing was fit or saved. Resubmitted with the data set
  named, qsub -v DATA=replication438 kodiak/pingpong.sh (the same run; the script is unchanged, as registered). For
  Ahn's data the registered command already names it (-v DATA=ahn2014). Air, same day: both long reruns of fold 1
  (replication) are unusable by the registered rule: NOVA group R-hat 1.559 (20.4 h), ORL + alpha 1.0504 (19.7 h).
- Hierarchical fits (paper 2, December 5): stopped. Every registered prediction (S1a-S5) is not tested in both samples
  under predictions/hierarchical.md's rule 3 (NOVA and ORL + alpha each have a fit still failing at the group level
  after its rerun; S4's mix includes ORL + alpha), so no remaining fit could change a verdict. Written into paper 2's
  Results (Hierarchical Fits, with tbl-hierarchical), Methods (the rule), Preregistration (stopped early) and the
  Discussion. Notation to settle in paper 3: paper 2 calls NOVA's decay of unchosen decks rho, and ETR4G calls the
  choice trace's rate rho.

## Ping Pong (ETR4G): the build result (December 5, 2026)

output/pooled/pingpong_replication438.txt (script 68c; Kodiak job resubmitted with -v DATA=replication438). Held-out
log-likelihood, replication438, against NOVA + habit (script 66b's fits):
- choice kernel: -11.8 (SE 64.0, z -0.18, better for 244 of 438). Ping Pong: -518.5 (SE 136.4, z -3.80, better for
  225 of 438). Ping Pong against the kernel: -506.7 (z -4.82). Against NOVA: kernel +115.1 (z 1.48), Ping Pong -391.6.
- Group means in every fold: kernel rho 0.60-0.62, betaT -0.01 to 0.07; Ping Pong rho 0.58-0.60, betaT 0.84-0.89.
  All fits settled (9 to 13 rounds).
- The registered rule: neither helps, so NOVA + habit is not changed, T3 is not run on Ahn's data, and P1-P3 are not
  run (they were for the chosen candidate). Reported as a registered negative result.
- Looked at afterwards (exploratory): Ping Pong's loss is broad, not a few people (median person +0.10, but 8 people
  below -20 and -228.1 even without the worst 10). The kernel's weight is near 0 on average but spread from -4.1 to
  3.1 across people (5th-95th, fold 1): some alternate, some stick; swapping NOVA's perseverance for it changes nothing
  in total.
- Reading: the flip pushes away from every deck just left, after gains too, but the return miss was mostly after a
  loss on that deck (ratio 0.70-0.75 after a loss, 0.87-0.94 after a gain). So the miss looks like a lasting effect of
  the loss on that deck's value, not a choice trace. A lead for paper 4, not a test here.

## Before writing: the last analyses (set December 5, 2026, before any of them is run)

Checked against H3DSB's planned exploratory analyses (section "Next: the exploratory part"), HKAR9's described
comparisons and KVMXS. Everything else registered is done. Three things are owed; each script is committed before it
is run, and each is described only (nothing is tested):

1. NOVA + habit against Centaur, each choice predicted from the earlier ones only (HKAR9, "Described, not tested"):
   script 57 with model nova_habit, the other sample's NOVA + habit group prior (Horstmann people: replication438's;
   replication people: Horstmann's), all participants, then script 57b with "habit", with and without Centaur's scores.
   Kodiak: qsub kodiak/forward_habit.sh (8 jobs; FW_SET, not DATA, because Kodiak sets DATA). The headline: how much
   of NOVA's gap to Centaur habit closes on the 104 people Centaur never trained on.
2. Deck shares in blocks of 20 trials, observed against simulated (H3DSB item 3; Lin et al., 2022): scripts/
   69_block_rates.R on the Mac. ORL + alpha, NOVA and NOVA + habit, each person's fold-1 fit with a group prior, 20
   simulations each, decks dealt in order where a study's decks are fixed sequences (script 66i's rule). Both
   samples; the replication sample also by payoff scheme. Seen before: script 66i's "share on own top deck" by block
   (replication only), not the shares by deck.
3. H3DSB item 4, the three parts that need no new runs: rnn/network_size.py. Part 1, per-person networks by number of
   variables against NOVA + habit and NOVA (held out); Part 2, forward networks by type against forward NOVA and
   NOVA + habit; Part 3, on the 104, forward networks against Centaur and forward NOVA / NOVA + habit. Seen before
   (December 4, rnn/edge_breakdown.py work): Part 1's totals of each type against NOVA + habit and NOVA, and the
   forward types against NOVA + habit's held-out scores (not against forward NOVA). Parts 2 and 3 not seen.
   Dropped: item 4's "students trained without a teacher" (new code and a Kodiak run; the teacher already beats its
   students where data allow, and it would change no conclusion). The paper says it was planned and not run.

Moved to paper 4 (not tested in paper 3): why people avoid a deck they left after a loss (the lead after Ping Pong:
the loss keeping that deck's value down, not a choice trace); habit in addiction (users vs controls on new clinical
data); losses losing their grip over the session; deck A's stickiness; DisRNN / learner types (questions 1-7); a
Bayesian (Kalman) learner. Not pursued: the neighbour-deck pattern (replication only, some studies; the task layout).
The paper 3 skeleton has a heading and a comment for each of these.

## Before writing: results (December 6, 2026)

Deck shares in blocks of 20 (scripts/69_block_rates.R, output/pooled/block_rates.txt). ORL + alpha, NOVA and NOVA +
habit share two misses, both samples:
- Early, people choose deck B more than any model simulates (trials 1-20: .369 vs .30-.32 Horstmann; .360 vs .30-.31
  replication), and in the replication sample deck D less (.228 vs .28). The models start every deck equal, so they
  cannot produce an early pull toward the big-win deck.
- Late, people keep moving to deck C and the models plateau (trials 81-100: replication .305 vs .24-.26; scheme 1 .374
  vs .22-.26); NOVA keeps people on B too long. Habit makes the late miss slightly worse (Horstmann C .195 vs .230):
  it holds people to early favourites. The same kind of miss as Lin et al. (2022) on decks A and B. Paper 4 lead: the
  late drift to C (learning that keeps going under habit), with "losses lose their grip".

The networks by size and against Centaur (rnn/network_size.py; NOVA + habit's forward lines still to come):
- Part 1 (per person, held out): structure matters more than size. Plain networks of any size lose to NOVA + habit in
  both samples, and stop improving past 3-4 units (plain4 to plain20 all about -700 to -1000). Deck-wise networks
  improve from one to two units per deck; in Horstmann two and three are equal (-354), in replication three is better
  (+313.4 over NOVA + habit, z 2.15). With as many numbers as NOVA (12), deckwise3 beats NOVA in replication (+440.2,
  z 3.00) but not in Horstmann (-312.5, z -3.50); plain12 loses in both. The teacher (50) is the only one far ahead,
  replication only.
- Part 2 (forward, shared, trained on the other sample): Horstmann people, plain8 and up and deckwise3 beat forward
  NOVA (plain12 +482.9, z 3.95; deckwise3 +387.8, z 4.18; plain50 +479.2 = N5); replication people, only deckwise3
  (+323.1, z 1.80 = N5); every other type loses. A network trained on 162 people transfers only with the deck-wise shape.
- Part 3 (the 104): Centaur beats every network and NOVA for almost everyone (Horstmann 17: networks -146 to -177,
  NOVA -241; replication 87: deckwise3 -933.7, NOVA -962.2). The networks close part of NOVA's gap in Horstmann
  (plain12 +95.7 over NOVA, about 40% of it) and almost none in replication (deckwise3 +28.5, 3%).
- NOVA + habit forward: the first copy back found no files; checking the Kodiak jobs.

Paper 2 (December 6): abstract and impact statement drafted into paper/paper2.qmd.
- NOVA + habit forward, first run (December 6): every job stopped with "d$choice: $ operator is invalid for atomic
  vectors". Script 57's nova_habit branch sourced script 66 after loading the data, and sourcing the model scripts
  runs script 10, whose check assigns a global d, overwriting the data. Fixed by loading script 66 before the data;
  nothing else in script 57 changes, and paper 2's forward runs (no nova_habit) were not affected. Resubmitted.

## NOVA + habit forward, and against Centaur (HKAR9 described; December 6, 2026)

Script 57 (fixed) on Kodiak, script 57b on the Mac (output/forward/log57b_*_habit*.txt, compare_*_habit*.rds);
rnn/network_size.py re-run with these (output/rnn/network_size.txt). Each choice predicted from the earlier ones only,
group prior from the other sample.
- NOVA + habit against NOVA, all participants: Horstmann +131.9 (SE 16.4, z 8.05, better for 121 of 162);
  replication438 +296.4 (SE 31.2, z 9.51, 298 of 438). Much larger than habit's held-out gain (T1: +41.5, z 1.69):
  habit helps most when the next choice has to be predicted from the past.
- Against the mixes: NOVA + habit alone ties the mix of eight in Horstmann (-0.1, z 0.00) and closes 45% of NOVA's gap
  to it in replication (-652.7 to -356.3, z -4.78); still below the mix of five (z -2.20 and -8.47).
- Against Centaur, on the 104 (registered as described: how much of the gap habit closes): habit closes 7.7% of
  NOVA's gap in Horstmann (+18.6 of 241.2; z 3.12, 14 of 17) and 5.6% in replication (+53.9 of 962.2; z 3.94, 62 of
  87). Centaur stays far ahead (NOVA + habit - Centaur: -222.7, z -5.53; -908.2, z -10.67).
- Against the forward networks (N5's comparison with habit added): in replication, the network trained on Horstmann
  (deckwise3) no longer beats NOVA + habit (+26.7, z 0.15; against NOVA it was +323.1, z 1.80): habit takes over
  92% of that edge. In Horstmann, the network trained on replication (plain50) still does (+347.3, z 3.10; against
  NOVA +479.2): habit takes 28%. On the 104, the networks' edge over NOVA + habit is small or none (Horstmann plain50
  +56.7, z 1.89; replication deckwise3 -25.5, z -0.35).
All of paper 3's analyses before writing are now done.

## Website figure: how a network pointed to habit (December 8, 2026; described, not registered)

rnn/habit_widget.py makes the research page's habit.json (run on the staged project files; numpy only). Held-out
four-deck probabilities for NOVA and NOVA + habit rebuilt fold by fold match the saved held-out scores (largest
difference 1.8e-15); totals match the notes (students - NOVA +277.6, z 1.87; habit +126.8, z 3.18; Horstmann students
- NOVA -327.8, z -3.68; habit +41.5, z 1.69).
- By how many times the chosen deck was picked before (replication438, students - NOVA): 0-4 -0.5 (z -0.01); 5-9
  -246.4 (z -4.09); 10-19 +39.0 (0.51); 20-29 +224.2 (4.72); 30-44 +221.7 (6.73); 45+ +39.5 (1.94). Habit - NOVA:
  +82.7 (4.95); -111.3 (-6.38); -156.9 (-7.19); +27.4 (1.92); +162.4 (9.07); +122.5 (7.11). So the network's edge
  sits on decks picked 20 or more times; habit catches 30+, not 20-29, and costs a little at 5-19.
- Check that this is not only the late session: trials 68-100 alone, students - NOVA at 20-29 +125.3 (z 3.04), 30-44
  +215.1 (6.88); trials 35-67 alone, 20-29 +98.2 (3.93), 30-44 +7.1 (0.58). Largely holds.
- Horstmann: the students lose to NOVA overall, and by count only 20-29 and 30-44 are positive (z 1.57, 1.24).
- Replay: 24 replication438 people drawn at random (seed 20261208).
