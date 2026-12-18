# Mass-conserving transition operator for sintering phase-field dynamics

Code for the paper "Mass-Conserving Operator Learning Turns Phase-Field
Simulations into Statistical Guidance on Sintering Time for Single-Crystal
Cathodes".

The operator advances the coupled density and grain-order fields of a
solid-state sintering phase-field model over prescribed time increments.
The density update is the discrete divergence of a predicted flux, so total
mass is conserved by construction under periodic boundary conditions.
Composed rollouts are used to predict single-crystallization times and to
screen large ensembles of initial microstructures for hold-time selection.

## Contents

| File | Purpose |
| --- | --- |
| `model.py` | network architecture, phase-field residuals, training losses |
| `dataset.py` | trajectory loading and transition-pair sampling |
| `train_main.py` | main training stage (event-weighted sampling, checkpoint selection) |
| `train.py` | residual-regularized final stage |
| `compute_events.py` | grain-consumption event times for the pair sampler |
| `rollout.py` | rollout, post-processing, event extraction, metrics |
| `generate_ic.py` | calibrated stochastic initial-condition generator |
| `eval_longhorizon.py` | long-horizon evaluation on validation and training sets |
| `eval_test.py` | evaluation on the independent held-out test set |
| `run_ensemble.py` | ensemble screening of 20,000 generated configurations |
| `ic_descriptors.py` | initial-microstructure descriptors and correlations (Supplementary Table 3) |
| `model_direct.py` | direct-density model variant for the Table 1 comparison |
| `eval_variants.py` | model-variant comparison on the monitoring set (Table 1) |
| `checkpoints/operator.pt` | trained model weights |
| `data/test_tags.json` | tags of the held-out test configurations |
| `data/monitor_tags.json` | tags of the model-selection monitoring set |
| `data/train_tags.json` | tags of the training trajectories |

## Requirements

Python 3.10+, PyTorch 2.x, NumPy, SciPy. See `requirements.txt`.

## Data layout

Each phase-field trajectory is stored as `<tag>.npz` with uint8-quantized
fields `fields_u8` of shape (T, 1 + C, H, W), snapshot times `times`, and
the channel count `n_channel`. Trajectories up to t = 500 are expected in
`dataset/` together with `split.json`, and extended trajectories (up to
t = 1200) in `dataset_ext/`. The reference trajectories are available from
the corresponding authors upon reasonable request owing to their size.

Ensemble initial configurations do not require stored data. They are
regenerated deterministically by `generate_ic.py` from the seeds recorded
in `results_ensemble/screening.csv`.

## Training

Event times for the pair sampler are extracted once from the reference
trajectories:

```
python compute_events.py
```

Main stage, from random initialization. Transition pairs are sampled from
the full-horizon training trajectories with grain-consumption events
over-represented at probability 0.5. Every 15 epochs the model is rolled
out on the monitoring set and scored by the median absolute
single-crystallization-time offset, with a conservative horizon-end offset
for censored predictions. The best-scoring checkpoint is saved as
best_sel.pt. Trajectories are held in RAM (about 150 GB for the full
training set).

```
python train_main.py --epochs 140 --batch 24 --lr 1e-3 --gap-max-s 50 \
    --p-event 0.5 --noise-std 0.01 --ckpt ckpt_main
```

Final residual-regularized stage, warm-started from the selected
checkpoint, with the normalized Cahn-Hilliard and Allen-Cahn residual
losses added for 10 epochs:

```
python train.py --data dataset --epochs 10 --batch 24 --lr 2e-5 \
    --gap-max-s 50 --noise-std 0.01 --init ckpt_main/best_sel.pt \
    --w-ac 2e-4 --w-ch 2e-4 --dt-pde-max 0.6 --ckpt ckpt_residual
```

The residual losses are normalized by the baseline residual magnitudes of
the warm-start model, measured on a validation batch at the start of the
stage.

## Evaluation

```
python eval_longhorizon.py     # validation and training sets, t <= 1200
python eval_test.py            # independent held-out test set (n = 22)
python run_ensemble.py         # 20,000-configuration ensemble screening
python ic_descriptors.py       # descriptor correlations (Supplementary Table 3)
python eval_variants.py        # model-variant comparison (Table 1)
```

`eval_test.py` excludes the configuration n14_s17, whose stored reference
extension was found to be corrupted, leaving the 22 test configurations
reported in the paper.

## License

MIT
