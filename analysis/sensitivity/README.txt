Recalculating Tables S22 and S23

Run python recalculate.py in this folder with Python 3.10+, pandas and
NumPy installed. The inputs architecture.csv and factorial.csv are the
unaltered all_scores.csv files from the two training exports. They share
the fixed-scaling randomly initialized ViT-L runs. Count those runs once.

The script selects the source-validation rate with the highest five-seed
mean per source and model. A tie favours the lower learning rate.
It writes directions.csv (means for Table S22), sensitivity.csv (Table S23
and additional model pairs), and seed_means.csv (training variability).

S, B and L mean randomly initialized ViT minus temporal CNN by size.
Fixed and source compare pretrained minus random ViT-L by optical scaler.
The column hard2km retains positives and only nearby negatives.
An omit_target row retains the zone as a source. A target row restricts
the analysis to the three transfers into that zone. No test labels
were used for learning-rate selection. All geographic omissions are
exploratory summaries of existing fits. These files reproduce the paired
contrasts from recorded AUCs. Patch-level predictions are required to
recompute those input AUCs or to change decision thresholds.
