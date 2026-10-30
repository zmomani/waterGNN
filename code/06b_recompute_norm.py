"""Recompute the per-node normalisation (mean and spread of pressure over pressurised training
steps) that 06_train_reconstructor.py saves beside each model, for a model whose norm file is
missing. The statistics depend only on the training run, not on the training itself.

  python 06b_recompute_norm.py --run intermittent_S48_noleak --tag s48_tuned
"""
import argparse
import numpy as np
import gnn_data as g
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--tag", required=True)
args = ap.parse_args()
MODELS = ROOT / "models"
run = g.load_run(args.run, 2018)
split = int(np.searchsorted(run["time"], np.datetime64("2018-11-01")))
warm = 4 * STEPS_PER_WEEK
train_idx = np.arange(warm, split)
_t, _l = run["truth"][train_idx[::12]], run["live"][train_idx[::12]]
MU = (_t * _l).sum(0) / np.maximum(_l.sum(0), 1)
SD = np.maximum(np.sqrt((((_t - MU) ** 2) * _l).sum(0) / np.maximum(_l.sum(0), 1)), 0.05)
np.savez(MODELS / f"norm_{args.tag}.npz", mu=MU, sd=SD)
print(args.tag, "mean pressure %.2f m, mean spread %.3f m" % (MU[g.IS_JUNCTION].mean(), SD[g.IS_JUNCTION].mean()))
