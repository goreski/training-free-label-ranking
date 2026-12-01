# training-free-label-ranking

Code for the paper "Training-free label ranking with tabular foundation models" (in preparation).

TabPFN, without training or tuning, as the base learner of standard label-ranking reductions, with complete and
incomplete training rankings.

## Setup

```bash
pip install -e ".[test]"
pytest
```

TabPFN downloads its model weights on first use; see the TabPFN documentation for access and licence terms. TabICL
downloads its checkpoints from Hugging Face (`jingang/TabICL`). The TabPFN and TabICL methods need a CUDA GPU. The
scores in the paper were computed on NVIDIA RTX 4090 GPUs with torch 2.9.1, tabpfn 9.0.0 and tabicl 2.2.0; on other
hardware they can differ slightly.

## Data

```bash
tflr data
```

This downloads the 21 label-ranking datasets from OpenML (the versions uploaded by the scikit-lr authors) into
`data/datasets/`. `data/published/` holds the Kendall's τ reported in the literature, one file per paper, each value
with its source table.

## Methods

| Method | Description |
|---|---|
| `rpc-tabpfn` | Ranking by pairwise comparison: one TabPFN classifier per pair of labels; labels ordered by summed win probabilities |
| `lw-tabpfn` | Label-wise: one TabPFN regressor per label, on its position |
| `rpc-lgbm`, `lw-lgbm` | The same reductions with LightGBM |
| `rpc-lgbm-small` | RPC with LightGBM and `min_child_samples=5` |
| `rpc-dt` | RPC with a decision tree and two-fold sigmoid calibration |
| `rpc-tabicl`, `lw-tabicl` | RPC and label-wise with TabICLv2 in place of TabPFN |
| `rpc-lgbm-tuned` | RPC with LightGBM, one of 12 settings chosen per training fold by 3-fold cross-validation on Kendall's τ over the observed labels, then refitted on the whole fold |
| `pair-tabpfn`, `pair-lgbm`, `pair-lgbm-small` | One model over all observed pairwise comparisons, the pair encoded as e_i − e_j |
| `comp-rpc-tabpfn`, `comp-lw-tabpfn`, `comp-rpc-lgbm` | Training rankings completed by a cross-fitted pooled model, then RPC or label-wise |
| `ft-pair-tabpfn`, `ft0-pair-tabpfn` | Pooled TabPFN fine-tuned on the training comparisons, and the same with zero epochs |

The suffixes `-m30` and `-m60` remove 30% and 60% of the labels from each training ranking; `-m0` keeps them all. The
suffixes `-f10`, `-f25` and `-f50` keep 10%, 25% and 50% of the training rows (nested subsets of each training fold),
for `rpc-tabpfn`, `rpc-lgbm` and `rpc-lgbm-small`.

## Reproducing the results

Repetition `r` of 10-fold cross-validation uses `KFold(10, shuffle=True, random_state=r)`, and labels are removed with
`RandomState(10 * r + fold)`. Each run writes its out-of-fold predictions to `results/rep<r>/<dataset>-<method>.npz`
and skips predictions that already exist.

```bash
for r in 0 1 2 3 4; do
  tflr run --rep $r --datasets not-large --methods rpc-tabpfn,rpc-lgbm
  tflr run --rep $r --datasets large --methods lw-tabpfn,rpc-lgbm
  tflr run --rep $r --datasets incomplete --methods rpc-tabpfn-m30,rpc-tabpfn-m60,rpc-lgbm-small-m30,rpc-lgbm-small-m60
done
tflr run --datasets all --methods lw-tabpfn,rpc-dt
tflr run --datasets large,bodyfat,segment,wisconsin,cpu,spo,heat,dtt --methods lw-lgbm
tflr run --datasets incomplete --methods rpc-lgbm-m30,rpc-lgbm-m60,rpc-lgbm-small-m0
tflr run --datasets incomplete --methods pair-tabpfn-m0,pair-tabpfn-m30,pair-tabpfn-m60,pair-lgbm-m0,pair-lgbm-m30,pair-lgbm-m60,pair-lgbm-small-m0,pair-lgbm-small-m30,pair-lgbm-small-m60
tflr run --datasets incomplete --methods comp-rpc-tabpfn-m30,comp-rpc-tabpfn-m60,comp-lw-tabpfn-m30,comp-lw-tabpfn-m60,comp-rpc-lgbm-m30,comp-rpc-lgbm-m60
tflr run --datasets incomplete --methods ft-pair-tabpfn-m30,ft-pair-tabpfn-m60,ft0-pair-tabpfn-m30,ft0-pair-tabpfn-m60
tflr run --datasets incomplete --methods rpc-tabpfn-f10,rpc-tabpfn-f25,rpc-tabpfn-f50,rpc-lgbm-f10,rpc-lgbm-f25,rpc-lgbm-f50,rpc-lgbm-small-f10,rpc-lgbm-small-f25,rpc-lgbm-small-f50
tflr run --datasets not-large --methods rpc-tabicl,rpc-lgbm-tuned
tflr run --datasets large --methods lw-tabicl,rpc-lgbm-tuned
tflr run --datasets incomplete --methods rpc-tabicl-m30,rpc-tabicl-m60,rpc-lgbm-tuned-m30,rpc-lgbm-tuned-m60
tflr evaluate
```

`--datasets` takes dataset names or the groups `all`, `large`, `not-large`, `semi-synthetic` and `incomplete`.
`evaluate` writes to `results/`:

| File | Content |
|---|---|
| `scores.csv` | Kendall's τ of every method, averaged over all its test folds |
| `main.csv` | TabPFN and RPC-LightGBM over the five repetitions |
| `bar.csv` | TabPFN against the best published τ per dataset, compared at the published precision |
| `ranks.csv` | Friedman tests and Holm's post-hoc tests against the published methods |
| `calibration.csv` | Sub-2 expected calibration error and Brier score of the pairwise probabilities |
| `robustness.csv` | First repetition: TabPFN, TabICLv2, and RPC-LightGBM with fixed and with tuned settings |
| `tuned.csv` | How often each LightGBM setting was chosen |

`--calibration-reps 0` restricts the calibration analysis to the first repetition.

## Baselines

IBLR, IB-PL and label ranking trees come from scikit-lr 0.3.0, which needs Python 3.13. In a separate environment:

```bash
pip install scikit-lr==0.3.0
python baselines/scikit_lr.py
python baselines/scikit_lr.py --missing 0.3 --datasets iris,wine,glass,vehicle,authorship,housing,stock,vowel,bodyfat,segment,wisconsin,cpu
python baselines/scikit_lr.py --missing 0.6 --datasets iris,wine,glass,vehicle,authorship,housing,stock,vowel,bodyfat,segment,wisconsin,cpu
```

## Licence

MIT
