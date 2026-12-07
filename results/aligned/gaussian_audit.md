# How the training target and its Gaussian are implemented, by model family (audit, 2026-12-06)

Read-only audit of `experiments/` (file:line references are to the code as of 2026-12-06). Summary for the paper.

## The common target (everything from the nested-CV protocol on)
`windowed.targets(game, scheme="gauss", B=3, sigma=1.5, shift=0, side=...)` (windowed.py:49-66), parameters from
`nested.TARGET` (nested.py:67):
- positives: anchors tau with |tau - t_e| <= 3 (`side="both"`), or t_e - 3 <= tau <= t_e (`side="left"`, used for every
  causal config with p_r = 0); labels are 0/1;
- the Gaussian is a SAMPLE WEIGHT on positives, w = exp(-d^2 / (2 * 1.5^2)) = 1, .80, .41, .135 at |d| = 0..3;
  overlapping events take the max; negatives weight 1;
- `windowed.balance` (windowed.py:69-75) scales positive weights so both classes carry equal total weight, then divides
  by the mean weight.
`tgt_common.target` (tgt_common.py:86-110) builds the same "hard" target for any event set (symmetric only), plus
"wsize" (weight x min(1, |dWP|/0.10)), "soft" (soft label = size; split into weighted positive and negative rows by
`expand`) and "hardneg" variants. `aligned_run.aligned_targets` (new) uses [t_e - 2, t_e + 5], Gaussian or flat.

## How the weight enters each family's fit
| Family | Target | Weight enters as | Notes |
|---|---|---|---|
| Logistic regression (WLinear "logreg"; nested, fmri_nested, fusion members, stable, rep_core, seq, fmri_interpret) | windowed.targets gauss3 | `LogisticRegression.fit(sample_weight=w)` (wmodels.py:43-45) | side "left" when p_r = 0 in nested/run_windows/fmri_nested; "both" in fusion/stable/rep/seq |
| "RBF SVM" (WLinear "svm_rbf") | same | Nystroem (300 comps) + `LinearSVC.fit(sample_weight=w)` (wmodels.py:38-45) | not a kernel SVC |
| Linear SVM | same | `LinearSVC.fit(sample_weight=w)` | |
| MLP (nested MLPTrack, mlp2, WMLP) | same | weighted BCE, sum(BCE * w) / sum(w) per minibatch (nested.py:129,136; wmodels.py:76,84) | |
| TCN / GRU / linear (seq_tcn) | same, "both" | full-batch weighted BCE; padding weight 0 (seq_tcn.py:124-144) | |
| Late fusion (fusion.Late, stable) | same | each member a weighted logistic regression; the percentile mix is unweighted, alpha a hyperparameter | |
| CorrCA / representation harness (rep_core) | rep_core.TGT = same | WLinear sample_weight; CorrCA itself is label-free | DVARS variant multiplies weights before balancing |
| Targets stream (tgt_run), two-stage | tgt_common.target / expand | `LogisticRegression.fit(sample_weight=wd)` (tgt_run.py:92-97) | soft labels only for "soft:" |
| RVM | gauss3 | IRLS gradient / Hessian weighted; basis centres chosen unweighted | |
| Stump / zlevel threshold | gauss3 | weights only pick the sign (1-D input): effectively IGNORED | |
| meandiff / "lda" (pupil2) | gauss3 | weighted class means; LDA whitening unweighted | |
| Mahalanobis, Student, GroupTemplate | — | ignore the passed y/w (by design, or refit on group data) | |
| Round-0 ablation (run.py + models.py: sklearn LDA, MatchedFilter, SKModel, torch MLP, RNN/GRU/LSTM/CNN/attention SeqModel) | HARD labels [e-2, e+5], NO Gaussian | sklearn class_weight="balanced" or torch pos_weight; LDA and MatchedFilter ignore class weights | the only family trained on the scoring window |

## Inconsistencies
1. Training window (|d| <= 3, symmetric) differs from the scoring window [t-2, t+5] for every family except the
   round-0 ablation; the aligned retrains (aligned_run.py) fix this. With the Gaussian centred on t_e the aligned
   Gaussian target differs from the old one only at d = -3 (dropped) and d = +4, +5 (weights 0.028, 0.004);
   "aligned flat" changes the training pressure much more.
2. Selection (inner-loop) labels differ: most families select on per-second AUPRC against their OWN training labels;
   run.py/models.py on the scoring labels; seq_stack on event AP; tgt_run on symmetric `sel_labels`. Causal configs are
   tuned on [e-3, e] but scored on [e-2, e+5]. (wmodels.py docstring "against the fixed scoring labels" is wrong.)
3. Weights silently inert in stump/zlevel, Mahalanobis, Student, GroupTemplate; partly in LDA whitening and RVM centres.
4. B = 3 and sigma = 1.5 everywhere the Gaussian is used.
