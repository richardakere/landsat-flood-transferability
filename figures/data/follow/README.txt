Small models, five seeds and 12 directed transfers. No pooled patch weighting.
Original years 2000/2006/2012/2018/2024. Historical 2000/2004/2009/2014/2018.
All 19 annual slices up to 2018 used for historical auxiliary features and source scaler.
The time window and spacing both change. Both evaluations are retrospective.
Selection maximizes mean source validation AUC over five seeds at each period. Common-rate results also reported.
Differences are ViT-S minus CNN-S. Historical minus original is a change in this contrast or a model-specific change.
KA_pair removes Kogi-Anambra in both directions. Other omissions exclude incoming transfers only.
Seeds describe training variation. Sources and targets are shared, so directions are dependent.
Calibration uses validation labels only. Local draws select 3 positives in Anambra/Sokoto and 5 in Kogi/Borno
among 50 samples, approximating the designed test mix. The class mix is assumed, not population prevalence.
Indices are sampled without replacement per draw, shared across models, sources, seeds and windows.
F1 thresholds maximize validation F1 with largest-threshold tie break. Local Platt fits logistic regression
on clipped logits (C=1, intercept) and uses 0.5. Ten equal-width ECE bins. Near FPR uses negatives within 2 km.
Raw probabilities are unchanged by F1 thresholding, so Brier and ECE are identical across threshold-only rows.
Each local metric averages 20 draws before averaging seeds and transfers. The draws are not independent regions.
