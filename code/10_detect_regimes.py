"""Step 10 - detection across supply regimes (experiments E1 to E4).

  E1  --tag cws_hide --ref continuous_CWS_noleak --val continuous_CWS_leaks --test continuous_CWS_leaks
  E2  --tag cws_hide --ref continuous_CWS_noleak --val continuous_CWS_leaks --test intermittent_S48_leaks
  E3  --tag s48_hide --ref intermittent_S48_noleak --val intermittent_S48_leaks --test intermittent_S48_leaks [--aware]

ref: leak-free 2018 run that fits the ridge baseline and the residual statistics.
val: 2018 run with leaks, used to choose the alarm settings.
test: run whose 2019 leaks are scored. Everything is taken at pressurised nodes
only: an unpressurised node neither adds to nor resets its accumulated residual.
"""
import argparse, itertools, json
import numpy as np
import pandas as pd
import torch
import gnn_data as g
import scoring
from gnn_model import Reconstructor
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--ref", required=True); ap.add_argument("--val", required=True); ap.add_argument("--test", required=True)
ap.add_argument("--aware", action="store_true")
ap.add_argument("--every", type=int, default=12)
ap.add_argument("--drop", type=int, default=0, help="number of sensors that have failed in the test year")
ap.add_argument("--drop-seed", type=int, default=0)
ap.add_argument("--residual", default="hidden", choices=["hidden", "normal"],
                help="hidden: expected (one sensor group hidden) minus reference (all sensors); "
                     "normal: hour-of-week normal of each node minus reconstruction from all sensors")
ap.add_argument("--wide", action="store_true", help="wider grid of detector settings")
ap.add_argument("--only", default="", help="run one model only (GNN, Ridge or MLP) and add it to the existing results")
ap.add_argument("--mute-caps", default="168,336,672,inf",
                help="candidate caps on the mute duration, in supply hours, chosen on the validation year with the other settings")
ap.add_argument("--mlp-seed", type=int, default=0)
args = ap.parse_args()
MODELS, RES = ROOT / "models", ROOT / "results"
MUTE_CAPS = [float(c) for c in args.mute_caps.split(",")]
norm = np.load(MODELS / f"norm_{args.tag}.npz"); MU, SD = norm["mu"], norm["sd"]
from gnn_load import load_model
model = load_model(args.tag, args.aware)
J = np.flatnonzero(g.IS_JUNCTION); JN = [g.NODES[i] for i in J]
NODE_PIPE = {}
for name, l in scoring._wn.links():
    NODE_PIPE.setdefault(l.start_node_name, name); NODE_PIPE.setdefault(l.end_node_name, name)
PIPES = [NODE_PIPE[n] for n in JN]
NDIST = np.array([[scoring._DIST[a][b] for b in JN] for a in JN], np.float32)
KEYS = ("time", "sensors", "level", "live", "since")


def field_gnn(run):
    sfx = f"_drop{args.drop}s{args.drop_seed}" if "dead" in run else ""
    cache = MODELS / f"field_{args.tag}_{run['name']}_{args.every}{sfx}.npy"
    if cache.exists():
        return np.load(cache)
    out = np.zeros((len(run["time"]), len(J)), np.float32)
    with torch.no_grad():
        for i in range(0, len(run["time"]), 64):
            sub = {k: run[k][i:i + 64] for k in KEYS}
            if "dead" in run:
                sub["dead"] = run["dead"]
            x = torch.tensor(g.node_features(sub, MU, SD, args.aware))
            out[i:i + 64] = (sum(model(g.hide(x, k)) for k in range(3)) / 3 - model(x))[:, J].numpy()
            if i % 1920 == 0:
                print(run["name"], i, "/", len(run["time"]), flush=True)
    np.save(cache, out)
    return out


def recon_gnn(run):
    """Reconstruction from all working sensors, standardised units, at junctions."""
    sfx = f"_drop{args.drop}s{args.drop_seed}" if "dead" in run else ""
    cache = MODELS / f"recon_{args.tag}_{run['name']}_{args.every}{sfx}.npy"
    if cache.exists():
        return np.load(cache)
    out = np.zeros((len(run["time"]), len(J)), np.float32)
    with torch.no_grad():
        for i in range(0, len(run["time"]), 64):
            sub = {k: run[k][i:i + 64] for k in KEYS}
            if "dead" in run:
                sub["dead"] = run["dead"]
            out[i:i + 64] = model(torch.tensor(g.node_features(sub, MU, SD, args.aware)))[:, J].numpy()
    np.save(cache, out)
    return out


HOW = None


def normal_field(tr):
    """Each junction's normal pressure for every hour of the week, from the training period: the mean of
    the model's own reconstruction over pressurised steps. Returned as a function of a run."""
    def how(t):
        return (t.dayofweek * 24 + t.hour).to_numpy()
    rec = tr["recon"]; L = tr["live"][:, J]; h = how(tr["time"])
    N = np.zeros((168, len(J)), np.float32)
    for k in range(168):
        m = h == k; n = np.maximum((L[m]).sum(0), 1)
        N[k] = (rec[m] * L[m]).sum(0) / n
    return lambda run: N[how(run["time"])]


def flat(run, keep):
    ok = run["live"][:, g.S_IDX] & ~run.get("dead", np.zeros(33, bool))
    z = np.where(ok, (run["sensors"] - MU[g.S_IDX]) / SD[g.S_IDX], 0.0)
    cols = [z[:, keep], run["level"] / 4.0, g.time_features(run["time"]), np.ones(len(z))]
    if args.aware:                                   # the baseline's form of supply awareness
        cols += [ok[:, keep].astype(float), run["state"].astype(float)]
    return np.column_stack(cols)


GROUP_OF = np.where(g.ALWAYS[J], -1, g.SECTOR[J])     # nodes that share a supply state share a fit


def fit_ridge(tr):
    Y = ((tr["truth"] - MU) / SD)[:, J]; L = tr["live"][:, J]
    maps = []
    for keep in [np.arange(33)] + [np.setdiff1d(np.arange(33), g.GROUPS[k]) for k in range(3)]:
        A = flat(tr, keep); W = np.zeros((A.shape[1], len(J)))
        for grp in np.unique(GROUP_OF):
            cols = np.flatnonzero(GROUP_OF == grp); rows = L[:, cols[0]]
            Ar = A[rows]
            W[:, cols] = np.linalg.solve(Ar.T @ Ar + 1e-3 * np.eye(A.shape[1]), Ar.T @ Y[rows][:, cols])
        maps.append((keep, W))
    return maps


def field_ridge(run, maps):
    return (sum(flat(run, keep) @ W for keep, W in maps[1:]) / 3 - flat(run, maps[0][0]) @ maps[0][1]).astype(np.float32)


def mlp_in(run, hidden=None):
    ok = run["live"][:, g.S_IDX] & ~run.get("dead", np.zeros(33, bool))
    if hidden is not None:
        ok = ok & ~hidden
    z = np.where(ok, (run["sensors"] - MU[g.S_IDX]) / SD[g.S_IDX], 0.0)
    return torch.tensor(np.column_stack([z, ok, run["level"] / 4.0, g.time_features(run["time"])]).astype(np.float32))


GROUP_MASK = np.zeros((3, 33), bool)
for _k in range(3):
    GROUP_MASK[_k, g.GROUPS[_k]] = True


def fit_mlp(tr, epochs=300):
    """Multilayer perceptron of about the size of the GNN, without the pipes; trained like the GNN,
    with one sensor group hidden per sample."""
    net = torch.nn.Sequential(torch.nn.Linear(71, 128), torch.nn.ReLU(), torch.nn.Linear(128, 128), torch.nn.ReLU(),
                              torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, len(J)))
    base = args.tag.replace('_tuned', '_hide')
    cache = MODELS / (f"mlp_{base}.pt" if args.mlp_seed == 0 else f"mlp_{base}_seed{args.mlp_seed}.pt")
    if cache.exists():
        net.load_state_dict(torch.load(cache)); return net.eval()
    torch.manual_seed(args.mlp_seed); rng = np.random.default_rng(args.mlp_seed); n = len(tr["time"])
    Y = torch.tensor(((tr["truth"] - MU) / SD)[:, J]); L = torch.tensor(tr["live"][:, J])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * (n // 64 + 1))
    for _ in range(epochs):
        X = mlp_in(tr, GROUP_MASK[rng.integers(0, 3, n)])
        for b in torch.randperm(n).split(64):
            loss = ((net(X[b]) - Y[b])[L[b]] ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    torch.save(net.state_dict(), cache)
    return net.eval()


def field_mlp(run, net):
    with torch.no_grad():
        return (sum(net(mlp_in(run, GROUP_MASK[k])) for k in range(3)) / 3 - net(mlp_in(run))).numpy()


def detect(z, live, times, kappa, h, mute_radius, calm_window, max_mute=np.inf):
    """One-sided cumulative sum per junction. A node muted by an alarm is released when its residual
    has been calm for calm_window supply hours, or, whatever its residual, after max_mute supply hours
    (the cap keeps a leak that is never repaired from silencing its neighbourhood for the rest of the year)."""
    c = np.zeros(z.shape[1]); muted = np.zeros(z.shape[1], bool); mt = np.zeros(z.shape[1]); out = []
    for t in range(len(z)):
        upd = live[t] & ~muted
        c[upd] = np.maximum(0.0, c[upd] + z[t, upd] - kappa)
        if muted.any():
            mt[muted & live[t]] += 1
            release = muted & (mt >= max_mute)
            if t >= calm_window and t % 6 == 0:
                lw = live[t - calm_window:t]; n = lw.sum(0)
                mean = (z[t - calm_window:t] * lw).sum(0) / np.maximum(n, 1)
                release |= muted & (n > 0) & (mean < kappa)
            c[release] = 0.0; mt[release] = 0; muted &= ~release
        if (c[~muted] > h).any():
            s = int(np.argmax(np.where(muted, -np.inf, c)))
            out.append((PIPES[s], times[t]))
            newly = (NDIST[s] <= mute_radius) & ~muted
            mt[newly] = 0; muted |= newly
    return out


def load(name, year):
    r = g.load_run(name, year, every=args.every); r["name"] = f"{name}_{year}"; return r

ref, val, test = load(args.ref, 2018), load(args.val, 2018), load(args.test, 2019)
if args.drop:                                        # the detector is fitted and tuned with all sensors working
    test["dead"] = np.zeros(33, bool)
    test["dead"][np.random.default_rng(args.drop_seed).choice(33, args.drop, replace=False)] = True
lab_val = pd.read_csv(OUT / args.val / "leak_flows.csv.gz", index_col=0, parse_dates=True)
lab_test = pd.read_csv(OUT / args.test / "leak_flows.csv.gz", index_col=0, parse_dates=True)
warm = int(np.searchsorted(ref["time"], np.datetime64("2018-01-29")))
split = int(np.searchsorted(ref["time"], np.datetime64("2018-11-01")))
train = {k: v[warm:split] for k, v in ref.items() if k != "name"}
todo = [args.only] if args.only else ["GNN", "Ridge"]
maps = fit_ridge(train) if "Ridge" in todo else None
net = fit_mlp(train) if "MLP" in todo else None
FIELD = dict(GNN=field_gnn, Ridge=lambda r: field_ridge(r, maps), MLP=lambda r: field_mlp(r, net))
if args.residual == "normal":
    RECON = dict(GNN=recon_gnn, Ridge=lambda r: (flat(r, maps[0][0]) @ maps[0][1]).astype(np.float32),
                 MLP=lambda r: net(mlp_in(r)).detach().numpy())
    NORMAL = {}
    for m in todo:
        tr = dict(train, recon=RECON[m](dict(train, name=ref["name"] + "_train")) if m != "GNN" else recon_gnn(ref)[warm:split])
        NORMAL[m] = normal_field(tr)
    FIELD = {m: (lambda r, m=m: NORMAL[m](r) - RECON[m](r)) for m in todo}

results, series = {}, {}
for mname, field in [(m, FIELD[m]) for m in todo]:
    f_ref, l_ref = field(ref)[split:], ref["live"][split:][:, J]
    n = np.maximum(l_ref.sum(0), 1)
    m = (f_ref * l_ref).sum(0) / n
    s = np.maximum(np.sqrt((((f_ref - m) ** 2) * l_ref).sum(0) / n), 1e-4)
    zs = {}
    for key, run in (("val", val), ("test", test)):
        zs[key] = np.where(run["live"][:, J], np.clip((field(run) - m) / s, -50, 50), 0.0)
    best = None
    GRID = ([0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], [10, 25, 50, 200, 800, 3200], [600.0, 1200.0], [24, 168, 720]) if args.wide \
        else ([0.5, 1.0, 1.5, 2.0], [50, 200, 800, 3200], [600.0, 1200.0], [24, 168])
    def val_score(kappa, h, rad, calm, cap):
        return scoring.score_detections(detect(zs["val"][warm:], val["live"][warm:][:, J], val["time"][warm:], kappa, h, rad, calm, cap),
                                        lab_val, "2018-01-29", "2018-12-31 23:55")
    for kappa, h, rad, calm in itertools.product(*GRID):          # alarm settings, no cap on the mute
        sc = val_score(kappa, h, rad, calm, np.inf)
        if best is None or sc["score"] > best[0]:
            best = (sc["score"], kappa, h, sc, rad, calm, np.inf)
    for cap in MUTE_CAPS:                                         # then the cap, with those settings fixed
        if not np.isinf(cap):
            sc = val_score(*best[1:3], *best[4:6], cap)
            if sc["score"] > best[0]:
                best = (sc["score"], best[1], best[2], sc, best[4], best[5], cap)
    _, kappa, h, sc_val, rad, calm, cap = best
    sc = scoring.score_detections(detect(zs["test"], test["live"][:, J], test["time"], kappa, h, rad, calm, cap),
                                  lab_test, "2019-01-01", "2019-12-31 23:55")
    d = sc.pop("detail"); sc_val.pop("detail")
    tp = d[d.kind == "TP"]
    starts = {p: max(lab_test.index[lab_test[p].to_numpy() > 0][0], pd.Timestamp("2019-01-01")) for p in tp.leak}
    delay = [(row.time - starts[row.leak]).total_seconds() / 3600 for row in tp.itertuples()]
    # attribution: leaks already active on 1 January 2019 (carried over from the validation year) against new ones
    carried = set(lab_test.columns[(lab_test.loc["2019-01-01 00:00"].to_numpy() > 0)])
    first_half = pd.Timestamp("2019-07-01")
    results[mname] = dict(kappa=kappa, h=h, mute_radius_m=rad, calm_hours=calm, max_mute_hours=(None if np.isinf(cap) else cap),
                          validation_2018={k: round(float(v), 3) for k, v in sc_val.items()},
                          test_2019={k: round(float(v), 3) for k, v in sc.items()},
                          median_hours_to_detection=round(float(np.median(delay)), 1) if delay else None,
                          median_distance_m=round(float(tp.distance.median()), 1) if len(tp) else None,
                          carried_over=dict(leaks=len(carried), found=int(tp.leak.isin(carried).sum()),
                                            score=round(float(tp.score[tp.leak.isin(carried)].sum()), 1),
                                            share_of_max=round(float(tp.score[tp.leak.isin(carried)].sum() / sc["max_score"]), 3)),
                          new_in_2019=dict(leaks=int(sc["leaks"]) - len(carried), found=int((~tp.leak.isin(carried)).sum()),
                                           score=round(float(tp.score[~tp.leak.isin(carried)].sum()), 1),
                                           share_of_max=round(float(tp.score[~tp.leak.isin(carried)].sum() / sc["max_score"]), 3)),
                          alarms_after_july=int((d.time >= first_half).sum()), last_alarm=str(d.time.max()) if len(d) else None)
    d.to_csv(RES / f"detections_{args.name}_{mname}.csv", index=False); series[mname] = d
    print(mname, json.dumps(results[mname]), flush=True)
_f = RES / f"detection_{args.name}.json"
if args.only:                                        # add to the results already stored, and leave the figure as it is
    results = (json.loads(_f.read_text()) if _f.exists() else {}) | results
    _f.write_text(json.dumps(results, indent=1)); raise SystemExit
_f.write_text(json.dumps(results, indent=1))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
INK, MUTED, GRID, BLUE, ORANGE = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "figure.dpi": 200, "savefig.bbox": "tight"})
lf = lab_test.loc["2019"]
act = {p: lf.index[lf[p].to_numpy() > 0] for p in lf.columns}
act = dict(sorted(((p, t) for p, t in act.items() if len(t)), key=lambda kv: kv[1][0]))
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.6), sharey=True, gridspec_kw=dict(wspace=0.06))
for ax, (mname, col) in zip(axs, [("GNN", BLUE), ("Ridge", ORANGE)]):
    d = series[mname]
    for i, (p, t) in enumerate(act.items()):
        ax.plot([t[0], t[-1]], [i, i], color="#c9c8c3", lw=3.2, solid_capstyle="butt", zorder=1)
        hit = d[(d.kind == "TP") & (d.leak == p)]
        if len(hit):
            ax.scatter(hit.time, [i] * len(hit), s=22, color=col, edgecolor="white", lw=0.6, zorder=3)
    fp = d[d.kind == "FP"]
    ax.scatter(fp.time, [len(act) + 0.2] * len(fp), marker="x", s=18, color=INK, lw=0.9, zorder=3)
    r = results[mname]["test_2019"]
    ax.set_title(f"{mname}: {int(r['TP'])} of {int(r['leaks'])} found, {int(r['FP'])} false alarms")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b")); ax.set_xlim(pd.Timestamp("2019-01-01"), pd.Timestamp("2020-01-01"))
    ax.grid(axis="y", visible=False)
axs[0].set_yticks(list(range(len(act))) + [len(act) + 0.2], list(act) + ["false alarms"], fontsize=6.5)
axs[0].invert_yaxis()
fig.savefig(RES / f"fig_detection_{args.name}.pdf"); fig.savefig(RES / f"fig_detection_{args.name}.png")
