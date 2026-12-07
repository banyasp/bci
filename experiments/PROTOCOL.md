# How we hunt: one definition of success for every model (pupil, fMRI, both)

Every model, whatever its input, is trained, chosen and scored the same way. Code: `experiments/nested.py`.

## 1. The question a model answers

At anchor second **T**, the model outputs a score for "an event (|ΔWP| ≥ 0.10) is happening around T". It may use input
from seconds **T − p_a … T + p_r**. The output is anchored at T; when it can be computed is T + p_r.

| Window type | p_a | p_r | Meaning |
|---|---|---|---|
| tunnel | 0 | 0 | only second T |
| causal | > 0 | 0 | only the past and T: an online alarm with no delay |
| semi-causal | ≥ 0 | > 0 | looks p_r s ahead: the alarm is p_r s late (report p_r as latency) |

Slow signals (fMRI: BOLD peaks ~4–8 s after neural activity) need semi-causal windows to see an event at all.
That is allowed, but the model is still anchored and scored at T, and its latency is p_r.

## 2. Training targets (training pressure only)

Gaussian blur: seconds within B = 3 s of an event are positives, each weighted exp(−d²/2σ²), σ = 1.5 (weight 1 at the
event second). Everything else is a negative with weight 1. Classes are rebalanced to equal total weight.
**Causal and tunnel windows get backward credit only** (anchors e − 3 … e), so their input never contains signal
from after the event. Semi-causal windows get credit on both sides. Targets never change how a model is *scored*.

## 3. Success (scoring), fixed for every model

Scoring windows around each event e:
- **detection** e − 2 … e + 5 s
- **anticipation** e − 3 … e + 0 s (an alarm after the event counts as false)

Per event (the main view), pooled over viewers and games. "Flagged" = the model's output is above threshold.
- **alarms** ("buzz once, then silence", main rule since 2026-12-05): when the output crosses the threshold the
  detector raises one alarm, then stays silent for 10 s; if the output is still above threshold after that, it alarms
  again (nested.alarm_onsets, REFRACTORY_S = 10)
- an event is **hit** if an alarm falls in its window; an alarm is **real** if it falls in any event's window
- **recall** = hits / events, **precision** = real alarms / alarms, **false alarms per minute**
- secondary rule (`*_chunk` fields, the rule used before 2026-12-05): hit if ANY flagged second falls in the window;
  runs of flagged seconds (gaps <= 2 s merged) count one alarm per 3 s, real if the 3 s touch an event window
- sensitivity check only: a +-10 s tolerance window

Targets: the main target is |dWP| >= 0.10 (40 events). Secondary: |dWP| >= 0.05 (94 events; E590_EVENT_MIN=0.05,
results in *_ge05 folders) and the dose-response analysis over all 260 plays (experiments/dose_response.py).

Per second (secondary): precision / recall over seconds inside scoring windows; AUPRC with a 30 s block bootstrap.

## 4. Thresholds

**Alert rates**, not raw scores: a score becomes "the share of the model's own training seconds scoring at least this".
Flagging alert rate ≤ a means the same thing for every fold and every model. Curves sweep a over 60 values
(0.05% … 60%).

## 5. Splits

- **Outer loop (measures)**: each game is the test game once; test predictions are pooled over the 9 folds.
- **Inner loop (chooses)**: the other 8 games are split into 4 validation pairs (each game validated once, events
  balanced). Each hyperparameter value: train on 6, score on 2, mean validation AUPRC over the 4 pairs. Best value is
  refit on all 8 and scored once on the test game.
- **Record** every outer fold's candidates, inner scores, choice and margin; flag configs whose folds disagree.
- **Final model**: the same recipe on all 9 games (4 validation groups of 2, 2, 2, 3).
- Never choose anything on test. Pick configs and operating points on the **validation** precision-recall curves
  (out-of-fold inner predictions), then read the test curve at the same alert rate.

## 6. Reporting

- Per-event precision-recall curves on validation and test; the **Pareto frontier** across configs on validation.
- Event AP (area under the per-event curve), per-second AUPRC with CI.
- Always alongside: random alarms, the clock-only model, and the simplest no-ML baseline for that input.
- A new model "beats the frontier" only if it lies above the current validation frontier over some recall range
  **and** its test curve agrees there.

## 7. Subjects and inputs

- Pupil: 15 viewers (subject "1" dropped), 20 Hz. fMRI: 14 subjects (07–20), 1 Hz. fMRI index i = pupil index i + 2.
- Each viewer is a separate input stream; models are pooled across viewers. Averaging viewers together (a "group"
  signal) is a different task and must be labelled as such.
- Never use `wp_home`, `surprise_*`, `suspense` or play flags as inputs. `luminance`, `motion`, `time_s`,
  `game_remaining_s` are allowed as inputs and baselines.

## 8. Protocol v2 (from 2026-12-06): stable settings, locked models

The user's concern: nested CV scores the *recipe*. If outer folds choose different hyperparameters, no single model
is described by the reported number. From now on:

1. **Selection rule: 1-SE.** Inner loop as before (4 validation pairs of the 8 training games). Order the candidates
   from simplest (strongest regularisation, fewest parameters) to most complex; choose the simplest candidate whose
   mean validation AUPRC is within one standard error (over the 4 pairs) of the best (`nested.select_hp`). Keep grids
   coarse (about 10x steps) and as small as the question allows. Report the plain "best" rule alongside when cheap.
2. **Stability is reported and required.** For each configuration report the share of the 9 outer folds that chose
   the modal setting (`nested.stability`). A configuration is **stable** if >= 8 of 9 folds agree. Headline claims
   and the frontier's default view use stable configurations only; unstable ones are shown greyed with the reason.
3. **Locked-specification check.** For each headline model: fix the modal setting and rerun leave-one-game-out with
   that fixed setting (no inner selection). This scores one model specification (9 refits, identical settings). The
   setting was chosen with all games' data, so label it as a check, not an independent estimate.
4. **Validation scores are optimistic.** The validation curve of the chosen candidate is the curve used to choose it
   (winner's curse; worst with many candidates and few validation events, e.g. the 14-viewer arm). Test is the
   honest number. Report both, never only validation.
5. **New viewer AND new game** (the deployment case): where feasible, also score leave-one-viewer-and-one-game-out:
   train on 13 viewers x 8 games, test on the held-out viewer x held-out game (14 x 9 cells, pooled).
6. **Brain-only.** Main models read only brain/pupil signals (deployment has no video). Video features are context or
   robustness checks. Never use wp_home, surprise_*, suspense or play flags as inputs. Clock-only is a baseline.
7. **Scoring** is unchanged: main per-event rule = one alarm then 10 s silence, detection window -2..+5 s; report
   test event AP, validation event AP, anticipation AP, precision and false alarms/min at 50% recall, and the 3 s-chunk
   AP as secondary. Targets other than |dWP| >= 0.10 must ALSO be scored against the main target.

9. **Leak (found 2026-12-06): `game_remaining_s` is the play-by-play game clock.** All 197 of its changes fall exactly
   on a play second, so it locates plays. It is banned as an input. Clock baselines use `time_s` and `time_s / T` only.
   Results that used it (`data.rep_time`: round-1 `clock`, `clock+feat3`; round-2 `clock+...`) are contaminated
   and must be labelled so or rerun.

## 10. Proposed amendments from the overnight run (2026-12-06; NOT yet adopted, pending Peter's decision)

Evidence for each is in the overnight report (claude.ai doc "Overnight research report") and `results/{tgt,rep,seq,stable}`.

1. **Time-only baseline next to every big-swing number.** The leak-free clock (logistic regression on t and t/T,
   `results/tgt` `clock2_*`) scores 0.137 test event AP under the main rule, close to single-viewer brain models,
   because big swings cluster late and the main rule lets a constantly high score re-alarm every 10 s.
2. **Onset rule as a second, conservative scoring rule** (`experiments/onset_rule.py`): an alarm only where the
   output crosses the threshold (above now, below the second before), then 10 s silence. The time-only score falls
   below random under it (0.037 vs 0.066); brain models keep 70-90% of their main-rule AP. Report both rules.
3. **State which second a semi-causal model's alarm claims** (or score on delivery time). Shifting the output d s
   later (output for T credited to T + d; the physical alarm time is unchanged) adds +0.02..0.05 event AP because
   symmetric training targets centre the output on the event while the -2..+5 s window is centred on e + 1.5 s.
   If kept, treat d as a hyperparameter chosen on validation per model (as in `experiments/seq_postproc.py`).
4. **1-SE ordering for mixing weights:** "simplest first" should start at the single-component ends, not the 50/50 mix;
   for post-processing choices consider a paired-SE version of the 1-SE rule (`seq_postproc.select_paired`).
5. **Training target:** train fMRI-containing models on every win-probability update (`tgt_common.target(g,
   "hard:all")`), still scoring on |dWP| >= 0.10; report play-level event sets (field goals, all plays) too, which are
   free of the time confound.
6. **Random-alarm reference:** draw independent scores for every viewer x game stream and average several draws
   (single-draw values vary by about +-0.005 around 0.063-0.072).
