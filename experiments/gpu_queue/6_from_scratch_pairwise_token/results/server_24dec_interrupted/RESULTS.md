# Experiment 6, `CPWF` seed 42: interrupted run (server, 24 Dec 2026)

`CPWF` started at 00:45 from `verifier_CJ_seed42` (experiment 8) on an RTX 6000. The SLURM job holding the GPU was
cancelled at 03:04 (not by the queue) at about step 7000, before the model was saved. **No model and no evaluation.**
Experiment 4 (`PWF`), queued after it, never started.

`CPWF_seed42_training_curve.jsonl` is the learning curve up to step 7000 (checks every 1000 steps on training and
held-out pairs). Held-out one-error pairs separated at > 0.05 (`held_k1.lower_005`): 0.28 at step 0, 0.57-0.74
between steps 3000 and 7000, while faithful summaries stayed high (mean score 0.78-0.97). This is a partial curve
only; it is not a result and should not be reported.
