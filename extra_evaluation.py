"""Extra evaluation for the report: ablation, threshold on validation, error analysis,
feature importance, route distribution, regression baselines. Weather is NOT included
(IEM archive not reachable from this environment), so 'B' = schedule + operational features."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (roc_auc_score, f1_score, precision_score, recall_score, roc_curve,
                             precision_recall_curve, confusion_matrix, mean_absolute_error, mean_squared_error)
from xgboost import XGBClassifier, XGBRegressor

OUT = "data/"   # needs data/feat.pkl = notebook df after section 2.1b (df.to_pickle)
FIG = "figures/"
import os; os.makedirs(FIG, exist_ok=True)
C1, C2, C3, GREY, INK = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#333333"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True})

df = pd.read_pickle(OUT + "feat.pkl")
R = {}

# ---------------- route distribution (Problem 4) ----------------
route = df["Origin"].astype(str) + "-" + df["Dest"].astype(str)
rc = route.value_counts()
R["routes"] = {"n_routes": int(len(rc)), "min": int(rc.min()), "median": float(rc.median()), "max": int(rc.max()),
               "top_route": rc.index[0], "bottom_route": rc.index[-1],
               "share_top20": float(rc.iloc[:20].sum() / rc.sum()),
               "routes_lt_1000": int((rc < 1000).sum()), "routes_lt_100": int((rc < 100).sum()),
               "q10": float(rc.quantile(.1)), "q90": float(rc.quantile(.9))}
fig, ax = plt.subplots(figsize=(6.2, 2.3))
ax.bar(np.arange(len(rc)), rc.values / 1000, color=C1, width=1.0, linewidth=0)
ax.set_xlabel("Directed routes, ranked by number of flights"); ax.set_ylabel("Flights (thousands)")
ax.set_xlim(-1, len(rc)); ax.grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(FIG + "routes.pdf"); plt.close(fig)

# ---------------- split (same as notebook) ----------------
CAT = ["Reporting_Airline", "Origin", "Dest", "DepWeekday"]
SCHED = ["Distance", "CRSElapsedTime", "CRSDepMinutes", "DepHour", "NearHoliday"]
OPS = ["PrevLegDepDelay", "MinsSincePrevLeg", "HasPrevLeg", "OriginRecentDelay", "OriginRecentLateShare",
       "OriginRecentDeps", "DestRecentDelay", "DestRecentLateShare", "DestRecentDeps", "RouteRecentDelay", "RouteRecentDeps"]
cutoff = df["SchedDep"].quantile(0.80)
train, test = df[df["SchedDep"] < cutoff].reset_index(drop=True), df[df["SchedDep"] >= cutoff].reset_index(drop=True)
del df
ytr, yte = train["ArrDel15"].values, test["ArrDel15"].values
rtr, rte = train["ArrDelay"].values, test["ArrDelay"].values
POS_W = (ytr == 0).sum() / (ytr == 1).sum()
R["split"] = {"train": len(train), "test": len(test), "pos_train": float(ytr.mean()), "pos_test": float(yte.mean())}

def prep(num):
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32), CAT),
                              ("num", StandardScaler(), num)])

def clf():
    return XGBClassifier(objective="binary:logistic", scale_pos_weight=POS_W, tree_method="hist", n_estimators=300,
                         max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1)

def scores(y, p, t):
    pr = (p >= t).astype(int)
    return {"P": precision_score(y, pr), "R": recall_score(y, pr), "F1": f1_score(y, pr), "AUC": roc_auc_score(y, p)}

def best_thr(y, p):
    pr, rc_, th = precision_recall_curve(y, p)
    f = 2 * pr[:-1] * rc_[:-1] / (pr[:-1] + rc_[:-1] + 1e-12)
    return float(th[np.argmax(f)])

val_cut = int(len(train) * 0.75)   # last quarter of train (= TimeSeriesSplit fold 3 validation block, roughly)
models, probas = {}, {}
for name, num in [("A_schedule", SCHED), ("B_sched_ops", SCHED + OPS)]:
    cols = CAT + num
    # threshold chosen on validation: fit on first 75% of train, choose F1-max threshold on the last 25%
    p = prep(num); Xa = p.fit_transform(train[cols].iloc[:val_cut]); Xv = p.transform(train[cols].iloc[val_cut:])
    m = clf().fit(Xa, ytr[:val_cut]); pv = m.predict_proba(Xv)[:, 1]
    thr = best_thr(ytr[val_cut:], pv)
    # final model on full train
    p = prep(num); Xtr = p.fit_transform(train[cols]); Xte = p.transform(test[cols])
    m = clf().fit(Xtr, ytr); pt = m.predict_proba(Xte)[:, 1]
    R[name] = {"at_0.5": scores(yte, pt, 0.5), "thr_val": thr, "at_thr": scores(yte, pt, thr),
               "val_auc": float(roc_auc_score(ytr[val_cut:], pv))}
    models[name] = (m, p, cols, Xte); probas[name] = pt
    print(name, json.dumps(R[name], indent=1))

# baseline proba for ROC plot (same as notebook)
WIN, SM = 180, 20
def keys(X): return pd.DataFrame({"route": X["Origin"].astype(str) + "-" + X["Dest"].astype(str), "window": X["CRSDepMinutes"] // WIN})
d = keys(train).assign(y=ytr.astype(float)); g = d["y"].mean()
br = d.groupby("route")["y"].agg(["sum", "count"]); rmean = (br["sum"] + SM * g) / (br["count"] + SM)
bc = d.groupby(["route", "window"])["y"].agg(["sum", "count"])
cmean = (bc["sum"] + SM * rmean.reindex(bc.index.get_level_values("route")).values) / (bc["count"] + SM)
k = keys(test); pb = pd.Series(cmean.reindex(pd.MultiIndex.from_frame(k)).values).fillna(pd.Series(k["route"].map(rmean).values)).fillna(g).values
R["baseline_auc_check"] = float(roc_auc_score(yte, pb))

fig, ax = plt.subplots(figsize=(3.3, 3.0))
for lab, p_, c in [("Route baseline", pb, GREY), ("XGB schedule only", probas["A_schedule"], C2), ("XGB + operational", probas["B_sched_ops"], C1)]:
    fpr, tpr, _ = roc_curve(yte, p_); ax.plot(fpr, tpr, color=c, lw=2, label=f"{lab} ({roc_auc_score(yte, p_):.3f})")
ax.plot([0, 1], [0, 1], color="#cccccc", lw=1, ls="--")
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(FIG + "roc.pdf"); plt.close(fig)

# ---------------- error analysis on model B ----------------
pt = probas["B_sched_ops"]; thr = R["B_sched_ops"]["thr_val"]; pred = (pt >= thr).astype(int)
R["cm_thr"] = confusion_matrix(yte, pred).tolist()
R["cm_05"] = confusion_matrix(yte, (pt >= 0.5).astype(int)).tolist()
bins = [-1e9, 0, 15, 30, 60, 120, 1e9]; labels = ["early", "0-14", "15-29", "30-59", "60-119", ">=120"]
b = pd.cut(rte, bins=bins, right=False, labels=labels)
eb = pd.DataFrame({"b": b, "pred": pred}).groupby("b", observed=True).agg(n=("pred", "size"), flagged=("pred", "mean"))
R["by_delay_bucket"] = eb.round(4).reset_index().to_dict("records")
fig, ax = plt.subplots(figsize=(3.3, 2.6))
cols_ = [GREY, GREY, C1, C1, C1, C1]
ax.bar(range(len(eb)), eb["flagged"] * 100, color=cols_, width=0.7)
for i, v in enumerate(eb["flagged"] * 100): ax.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=7, color=INK)
ax.set_xticks(range(len(eb))); ax.set_xticklabels(eb.index, fontsize=7)
ax.set_xlabel("Actual arrival delay (minutes)"); ax.set_ylabel("Flagged as delayed (%)"); ax.set_ylim(0, 105); ax.grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(FIG + "buckets.pdf"); plt.close(fig)

def grp(key):
    t = pd.DataFrame({"k": key, "y": yte, "p": pt, "pr": pred})
    return t.groupby("k", observed=True).apply(lambda s: pd.Series({"n": len(s), "rate": s.y.mean(),
        "AUC": roc_auc_score(s.y, s.p) if s.y.nunique() > 1 else np.nan, "F1": f1_score(s.y, s.pr),
        "pred_rate": s.pr.mean()}), include_groups=False).round(3)
R["by_month"] = grp(test["SchedDep"].dt.month).reset_index().to_dict("records")
R["by_origin"] = grp(test["Origin"].astype(str)).sort_values("AUC").reset_index().to_dict("records")
hb = pd.cut(test["DepHour"], [0, 9, 13, 17, 24], right=False, labels=["<9", "9-12", "13-16", "17-23"])
R["by_hour"] = grp(hb).reset_index().to_dict("records")
R["by_prevleg"] = grp(np.where(test["PrevLegDepDelay"] >= 15, "prev leg late", "prev leg on time")).reset_index().to_dict("records")
troute = test["Origin"].astype(str) + "-" + test["Dest"].astype(str)
pr_ = grp(troute); pr_["train_n"] = rc.reindex(pr_.index).values
pr_ = pr_[pr_["n"] >= 200]
R["route_auc_vs_size_spearman"] = float(pr_["AUC"].corr(pr_["train_n"], method="spearman"))
R["route_auc_quantiles"] = pr_["AUC"].quantile([0, .1, .5, .9, 1]).round(3).to_dict()
R["n_test_routes_200"] = int(len(pr_))

# ---------------- feature importance ----------------
m, p, cols, Xte = models["B_sched_ops"]
names = p.get_feature_names_out()
gain = m.get_booster().get_score(importance_type="gain")
gain = pd.Series({names[int(k[1:])]: v for k, v in gain.items()})
base_name = lambda n: n.split("__", 1)[1].rsplit("_", 1)[0] if n.startswith("cat__") else n.split("__", 1)[1]
# for categoricals, map onehot -> original column
def orig(n):
    s = n.split("__", 1)[1]
    for c in CAT:
        if s.startswith(c + "_"): return c
    return s
gain_g = gain.groupby(gain.index.map(orig)).sum().sort_values(ascending=False)
R["gain_share"] = (gain_g / gain_g.sum()).round(4).to_dict()
# permutation importance (group-wise) on 60k test sample, AUC drop
rng = np.random.default_rng(0); idx = rng.choice(len(test), 60000, replace=False)
Xs = test[cols].iloc[idx].reset_index(drop=True); ys = yte[idx]
base_auc = roc_auc_score(ys, m.predict_proba(p.transform(Xs))[:, 1]); perm = {}
for c in cols:
    drops = []
    for r in range(2):
        Xp = Xs.copy(); Xp[c] = Xp[c].sample(frac=1, random_state=r).values
        drops.append(base_auc - roc_auc_score(ys, m.predict_proba(p.transform(Xp))[:, 1]))
    perm[c] = float(np.mean(drops))
perm = pd.Series(perm).sort_values(ascending=False)
R["perm_auc_drop"] = perm.round(4).to_dict(); R["perm_base_auc"] = float(base_auc)
top = perm.iloc[:12][::-1]
fig, ax = plt.subplots(figsize=(3.3, 3.0))
colors = [C1 if c in OPS else C2 for c in top.index]
ax.barh(range(len(top)), top.values, color=colors, height=0.65)
ax.set_yticks(range(len(top))); ax.set_yticklabels(top.index, fontsize=7)
ax.set_xlabel("Test ROC-AUC drop when shuffled"); ax.grid(axis="y", visible=False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=C1, label="operational"), Patch(color=C2, label="schedule")], frameon=False, fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(FIG + "importance.pdf"); plt.close(fig)

# ---------------- regression baselines + XGB regressor (B) ----------------
med = np.median(rtr)
R["reg"] = {"median_pred": {"value": float(med), "MAE": mean_absolute_error(rte, np.full_like(rte, med)),
                            "RMSE": mean_squared_error(rte, np.full_like(rte, med)) ** .5},
            "zero_pred_MAE": mean_absolute_error(rte, np.zeros_like(rte)),
            "mean_pred": {"value": float(rtr.mean()), "MAE": mean_absolute_error(rte, np.full_like(rte, rtr.mean()))}}
for name, num in [("A_schedule", SCHED), ("B_sched_ops", SCHED + OPS)]:
    cols = CAT + num; pp = prep(num); Xtr = pp.fit_transform(train[cols]); Xte_ = pp.transform(test[cols])
    mr = XGBRegressor(objective="reg:squarederror", subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                      n_estimators=100, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1).fit(Xtr, rtr)
    pr2 = mr.predict(Xte_); dl = rte >= 15
    R["reg"][name] = {"MAE": mean_absolute_error(rte, pr2), "RMSE": mean_squared_error(rte, pr2) ** .5,
                      "MAE_delayed": mean_absolute_error(rte[dl], pr2[dl]), "MAE_ontime": mean_absolute_error(rte[~dl], pr2[~dl])}
    # robust objective: absolute error (MAE-optimal) as an extra experiment
    if name == "B_sched_ops":
        ma = XGBRegressor(objective="reg:absoluteerror", tree_method="hist", n_estimators=300, max_depth=6,
                          learning_rate=0.1, random_state=42, n_jobs=-1).fit(Xtr, rtr)
        pa = ma.predict(Xte_)
        R["reg"]["B_abs_loss"] = {"MAE": mean_absolute_error(rte, pa), "RMSE": mean_squared_error(rte, pa) ** .5}
R["reg"]["arr_delay_quantiles_test"] = pd.Series(rte).quantile([.1, .25, .5, .75, .9, .99]).to_dict()
R["reg"]["arr_delay_quantiles_train"] = pd.Series(rtr).quantile([.5, .75, .9, .99]).to_dict()

# monthly delay rate figure (all data)
json.dump(R, open(OUT + "results.json", "w"), indent=1, default=float)
print(json.dumps(R, indent=1, default=float))
