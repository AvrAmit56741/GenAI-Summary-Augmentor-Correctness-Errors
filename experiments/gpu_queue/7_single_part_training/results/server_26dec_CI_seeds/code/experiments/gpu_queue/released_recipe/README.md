# Shared files of experiments 7 and 8

`run.sh`, `runs.tsv` and `hyperparameters_released_recipe.args` train the released recipe on dataset 7
(`thesisdatasets/finetune_datasets/7_verifier_released_recipe_clean/`). Models go to `./outputs`, tables to `./results`,
so the joint model (`CJ`, experiment 8) and the single-part models (`CI`, `CN`, experiment 7) appear in the same tables.

Settings: those of the released run (`dicta-il/neodictabert`, cross-entropy, learning rate 2e-5, effective batch 16,
500 warm-up steps, evaluation and checkpoint every 500 steps, best checkpoint by validation F1, 4,096 tokens), with
two changes: batch 1 with accumulation 16 and no padding to the maximum length (memory; the reproduction R0 already
used batch 1 with accumulation 16), and a fixed number of 1,140 optimizer steps for every arm, which is the length of the released run
(1,139). The joint file gives 1,110 steps per epoch, so 1,140 steps are 1.03 epochs; for the Hebrew-article rows
(485 steps per epoch) they are 2.35 epochs and for the translated rows (625 per epoch) 1.82. Every arm therefore gets
the same number of updates and the same warm-up, and differs only in its rows.
