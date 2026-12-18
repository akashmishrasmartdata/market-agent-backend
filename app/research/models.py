"""
Trade outcome prediction models (P3.5) and their contribution (the AI Model Contribution Report).

What they predict, for a trade a rule would take: the chance the target is reached before the stop, the expected net
result (R), the downside (the worst point against the trade, R) and how long it lasts (bars).

    logreg      logistic regression (median-filled, scaled): the baseline every other model must beat
    xgboost     XGBoost, LightGBM, CatBoost: gradient-boosted trees, the same features
    ensemble    the mean of the three tree models; stacking = a logistic regression on their out-of-fold answers
    garch       GARCH(1,1) per stock (fitted on training sessions only, run forward): forecast volatility over realised,
                a feature (its contribution = the trees with and without it and the HMM feature)
    hmm         a 3-state Gaussian HMM on Nifty 50's daily return and range (fitted on training sessions), FILTERED
                state probabilities (the forward pass only: a smoothed probability would read later sessions): a feature
    isoforest   IsolationForest on the training trades' features: does skipping the most unusual 10% help?
    not run     Kronos and Chronos-2 (no forecasting server reachable from the research; their pre-training data may
                also contain these very sessions, a look-ahead risk), FinBERT (no historical news here), the LLM
                supervisor (a language model has read about the market after these dates: any backtest of it looks
                ahead; it may only explain trades in the forward shadow test, never take or veto one)

Training is on the TRAINING sessions only, with a purged walk-forward inside them (expanding window, 2 sessions of
embargo before each test block) for the out-of-fold answers that set the calibration (isotonic), the stacking and
each model's threshold. The threshold rule is fixed here: the probability above which the out-of-fold trades' mean net
R is highest while at least 30% of the trades are kept. Validation and 2026 are only predicted, never fitted on.
"""

from __future__ import annotations

import math
import os
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import features as F
from . import stats as St
from . import store as S

MODELS = ("logreg", "xgboost", "lightgbm", "catboost")
EMBARGO = 2
FOLDS = 5
MIN_KEEP = 0.30
ANOMALY_SHARE = 0.10
NOT_RUN = {
    "kronos": "not run: no forecasting server is reachable from the research run, and its pre-training data may include these sessions (look-ahead)",
    "chronos2": "not run: same as Kronos (the ML server's Chronos-Bolt is also broken)",
    "finbert": "not run: there is no historical news or announcement data for 2024-2026 here",
    "llm_supervisor": "not backtested: a language model knows what happened after these dates, so any backtest of it looks ahead; it may only explain trades in the forward shadow test, never take or veto one",
}


def _quiet():
    warnings.filterwarnings("ignore")
    os.environ.setdefault("PYTHONWARNINGS", "ignore")


def make(name: str, threads: int = 4, seed: int = 7):
    _quiet()
    if name == "logreg":
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                             n_jobs=threads, random_state=seed, eval_metric="logloss", verbosity=0)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=300, num_leaves=15, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              min_child_samples=100, n_jobs=threads, random_state=seed, verbose=-1)
    if name == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=300, depth=5, learning_rate=0.05, verbose=0, thread_count=threads, random_seed=seed,
                                  allow_writing_files=False)
    raise ValueError(name)


def regressor(threads: int = 4, seed: int = 7):
    _quiet()
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=300, num_leaves=15, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                         min_child_samples=100, n_jobs=threads, random_state=seed, verbose=-1)


# --- GARCH and HMM (fitted on training sessions only) ----------------------------------------------------------------------

def garch_params(store: S.Store, symbols: List[str], train_end_day: int) -> Dict[str, dict]:
    """GARCH(1,1) per stock on daily % returns before the end of training."""
    _quiet()
    from arch import arch_model
    out = {}
    for s in symbols:
        try:
            d = store.daily(s)
            keep = d.day <= train_end_day
            r = np.diff(np.log(d.c[keep])) * 100
            r = r[np.isfinite(r)][-1500:]
            if len(r) < 250:
                continue
            res = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="normal").fit(disp="off")
            p = res.params
            out[s] = {"mu": float(p["mu"]), "omega": float(p["omega"]), "alpha": float(p["alpha[1]"]), "beta": float(p["beta[1]"])}
        except Exception:  # noqa: BLE001 - a stock the fit fails on gets no GARCH feature
            continue
    return out


def hmm_filtered(store: S.Store, train_end_day: int, states: int = 3, seed: int = 7) -> Tuple[Dict[int, float], dict]:
    """{day: the filtered probability, after that day's close, of the most volatile state} from a Gaussian HMM on Nifty
    50's daily log return and log range, fitted on days up to the end of training."""
    _quiet()
    from hmmlearn.hmm import GaussianHMM
    X, days = _hmm_inputs(store.daily("^NSEI"))
    tr = days <= train_end_day
    m = GaussianHMM(n_components=states, covariance_type="full", n_iter=200, random_state=seed)
    m.fit(X[tr])
    stress = int(np.argmax([np.trace(c) for c in m.covars_]))
    params = {"means": m.means_.tolist(), "covars": [c.tolist() for c in m.covars_], "transmat": m.transmat_.tolist(),
              "startprob": m.startprob_.tolist(), "stress": stress}
    probs = hmm_apply(params, X)
    info = {"states": states, "stress_state": stress, "train_days": int(tr.sum()), "params": params,
            "state_vol": [float(np.sqrt(c[0, 0])) for c in m.covars_], "stress_share_train": float(probs[tr].mean())}
    return {int(d): float(p) for d, p in zip(days, probs)}, info


def _hmm_inputs(md: S.Bars) -> Tuple[np.ndarray, np.ndarray]:
    r = np.diff(np.log(md.c))
    rg = np.log(md.h[1:] / md.l[1:])
    X = np.column_stack([r * 100, np.log(np.maximum(rg, 1e-5))])
    days = md.day[1:]
    ok = np.isfinite(X).all(1)
    return X[ok], days[ok]


def hmm_apply(params: dict, X: np.ndarray) -> np.ndarray:
    """The forward filter with fixed parameters (no smoothing: each day sees only itself and earlier days): the
    probability of the stress state after each day's close."""
    from scipy.stats import multivariate_normal
    k = len(params["means"])
    logb = np.column_stack([multivariate_normal(params["means"][i], params["covars"][i], allow_singular=True).logpdf(X) for i in range(k)])
    T = np.asarray(params["transmat"])
    alpha = np.zeros((len(X), k))
    for t in range(len(X)):
        pred = np.asarray(params["startprob"]) if t == 0 else alpha[t - 1] @ T
        a = np.log(np.maximum(pred, 1e-300)) + logb[t]
        a = np.exp(a - a.max())
        alpha[t] = a / a.sum()
    return alpha[:, params["stress"]]


# --- the dataset -----------------------------------------------------------------------------------------------------------

def design(ds: dict) -> Tuple[np.ndarray, List[str]]:
    """Features + the rule's area (one-hot), side and barrier."""
    X = ds["X"].astype(np.float32)
    from .hypotheses import LIBRARY
    areas = np.array([LIBRARY[r].area for r in ds["rule"]])
    cols = list(ds["names"])
    extra = [(areas == a).astype(np.float32) for a in F.AREAS]
    cols += [f"area_{a}" for a in F.AREAS]
    extra.append(ds["side"].astype(np.float32))
    cols.append("side")
    for b in ("A", "B", "C"):
        extra.append((ds["barrier"] == b).astype(np.float32))
        cols.append(f"barrier_{b}")
    return np.column_stack([X] + extra), cols


def folds(days: np.ndarray, k: int = FOLDS, embargo: int = EMBARGO) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Expanding-window walk-forward over the training sessions: (fit rows, test rows) for blocks 1..k-1, the fit rows
    ending `embargo` sessions before the test block."""
    u = np.unique(days)
    blocks = np.array_split(u, k)
    out = []
    for i in range(1, k):
        first = blocks[i][0]
        j = int(np.searchsorted(u, first))
        fit_days = u[:max(j - embargo, 0)]
        out.append((np.isin(days, fit_days), np.isin(days, blocks[i])))
    return out


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    k = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = k == b
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)


def scores(p: np.ndarray, y: np.ndarray) -> dict:
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    if len(np.unique(y)) < 2 or len(y) < 20:
        return {"n": int(len(y))}
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    return {"n": int(len(y)), "base_rate": float(y.mean()), "auc": float(roc_auc_score(y, p)), "brier": float(brier_score_loss(y, pc)),
            "brier_base": float(brier_score_loss(y, np.full(len(y), y.mean()))), "log_loss": float(log_loss(y, pc)), "ece": ece(p, y)}


def threshold(p: np.ndarray, r: np.ndarray) -> Optional[float]:
    """The fixed rule: the cut with the highest mean net R among the trades above it, keeping at least 30%."""
    if len(p) < 50:
        return None
    qs = np.quantile(p, np.linspace(0, 1 - MIN_KEEP, 15))
    best, cut = -1e9, None
    for q in qs:
        m = p >= q
        if m.mean() >= MIN_KEEP and r[m].mean() > best:
            best, cut = float(r[m].mean()), float(q)
    return cut


def train(ds: dict, train_mask: np.ndarray, threads: int = 4, seed: int = 7, log=print) -> dict:
    """Fit every model on the training rows (out-of-fold first, then on all of them). Returns the fitted models,
    calibrators, thresholds and the out-of-fold scores."""
    from sklearn.ensemble import IsolationForest
    from sklearn.impute import SimpleImputer
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    X, cols = design(ds)
    y = (ds["label"] == 1).astype(int)
    r = ds["r"].astype(float)
    days = S.day_of(ds["t_entry"].astype(np.int64))
    Xt, yt, rt, dt = X[train_mask], y[train_mask], r[train_mask], days[train_mask]
    fl = folds(dt)
    oof = {m: np.full(len(yt), np.nan) for m in MODELS}
    oof_nogh = np.full(len(yt), np.nan)
    gh = [i for i, c in enumerate(cols) if c in ("garch_ratio", "hmm_p_stress")]
    keep_cols = [i for i in range(len(cols)) if i not in gh]
    for fi, (a, b) in enumerate(fl):
        if a.sum() < 200 or len(np.unique(yt[a])) < 2:
            continue
        for m in MODELS:
            mdl = make(m, threads, seed)
            mdl.fit(Xt[a], yt[a])
            oof[m][b] = mdl.predict_proba(Xt[b])[:, 1]
        mdl = make("lightgbm", threads, seed)
        mdl.fit(Xt[a][:, keep_cols], yt[a])
        oof_nogh[b] = mdl.predict_proba(Xt[b][:, keep_cols])[:, 1]
        log(f"  fold {fi + 1}/{len(fl)}: fit {int(a.sum())} trades, tested {int(b.sum())}")
    has = ~np.isnan(oof["lightgbm"])
    out: dict = {"cols": cols, "oof_rows": int(has.sum()), "train_rows": int(len(yt)), "folds": len(fl), "embargo_sessions": EMBARGO}
    calib, thr, oof_scores = {}, {}, {}
    oof_cal = {}
    for m in MODELS:
        if has.sum() < 100:
            break
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof[m][has], yt[has])
        calib[m] = iso
        oof_cal[m] = iso.predict(oof[m][has])
        thr[m] = threshold(oof_cal[m], rt[has])
        oof_scores[m] = scores(oof[m][has], yt[has])  # raw out-of-fold answers (calibrated ones were fitted on these rows)
    stack = None
    if has.sum() >= 100:
        ens = np.mean([oof_cal[m] for m in ("xgboost", "lightgbm", "catboost")], axis=0)
        thr["ensemble"] = threshold(ens, rt[has])
        oof_scores["ensemble"] = scores(np.mean([oof[m][has] for m in ("xgboost", "lightgbm", "catboost")], axis=0), yt[has])
        stack = LogisticRegression(max_iter=1000).fit(np.column_stack([oof_cal[m] for m in MODELS]), yt[has])
        sp = stack.predict_proba(np.column_stack([oof_cal[m] for m in MODELS]))[:, 1]
        thr["stacking"] = threshold(sp, rt[has])
        oof_scores["stacking"] = {**scores(sp, yt[has]), "note": "fitted on these out-of-fold answers (in-sample); see validation"}
        nogh = ~np.isnan(oof_nogh) & has
        oof_scores["lightgbm_without_garch_hmm"] = scores(oof_nogh[nogh], yt[nogh])
        oof_scores["lightgbm_same_rows"] = scores(oof["lightgbm"][nogh], yt[nogh])
        out["oof_index"] = np.flatnonzero(train_mask)[has]  # rows of ds with an out-of-fold answer
        out["oof_ensemble"] = ens
    # final models on every training row
    final = {}
    for m in MODELS:
        mdl = make(m, threads, seed)
        mdl.fit(Xt, yt)
        final[m] = mdl
    nogh_final = make("lightgbm", threads, seed).fit(Xt[:, keep_cols], yt)
    regs = {}
    for name, target in (("net_r", r), ("mae_r", ds["mae_r"].astype(float)), ("bars", ds["bars"].astype(float))):
        regs[name] = regressor(threads, seed).fit(Xt, target[train_mask])
    imp = SimpleImputer(strategy="median").fit(Xt)
    iso_f = IsolationForest(n_estimators=200, random_state=seed, n_jobs=threads).fit(imp.transform(Xt))
    an_train = -iso_f.score_samples(imp.transform(Xt))
    out.update({"final": final, "calib": calib, "threshold": thr, "stack": stack, "oof_scores": oof_scores, "regs": regs, "nogh": nogh_final,
                "keep_cols": keep_cols, "imputer": imp, "isoforest": iso_f, "anomaly_cut": float(np.quantile(an_train, 1 - ANOMALY_SHARE)),
                "importance": _importance(final.get("lightgbm"), cols)})
    return out


def _importance(mdl, cols: List[str]) -> List[Tuple[str, float]]:
    if mdl is None or not hasattr(mdl, "feature_importances_"):
        return []
    imp = np.asarray(mdl.feature_importances_, float)
    imp = imp / imp.sum() if imp.sum() > 0 else imp
    order = np.argsort(-imp)[:20]
    return [(cols[i], round(float(imp[i]), 4)) for i in order]


def predict(fit: dict, ds: dict, mask: np.ndarray) -> Dict[str, np.ndarray]:
    """Calibrated probabilities of every model (and the ensemble, stacking), the regressions and the anomaly score."""
    X, _ = design(ds)
    Xm = X[mask]
    out: Dict[str, np.ndarray] = {}
    if not len(Xm):
        return out
    for m in MODELS:
        p = fit["final"][m].predict_proba(Xm)[:, 1]
        out[m] = fit["calib"][m].predict(p) if m in fit["calib"] else p
    out["ensemble"] = np.mean([out[m] for m in ("xgboost", "lightgbm", "catboost")], axis=0)
    if fit.get("stack") is not None:
        out["stacking"] = fit["stack"].predict_proba(np.column_stack([out[m] for m in MODELS]))[:, 1]
    p = fit["nogh"].predict_proba(Xm[:, fit["keep_cols"]])[:, 1]
    out["lightgbm_without_garch_hmm"] = fit["calib"]["lightgbm"].predict(p) if "lightgbm" in fit["calib"] else p
    for name, reg in fit["regs"].items():
        out[f"pred_{name}"] = reg.predict(Xm)
    out["anomaly"] = -fit["isoforest"].score_samples(fit["imputer"].transform(Xm))
    return out


def contribution(fit: dict, ds: dict, mask: np.ndarray, label: str, seed: int = 7) -> dict:
    """On some trades (a period, a rule): every model's filter (its fixed threshold) against taking them all: kept
    share, mean net R kept, the improvement with its 90% range (sessions drawn together) and the classification scores."""
    pr = predict(fit, ds, mask)
    if not pr:
        return {"label": label, "trades": 0}
    r = ds["r"][mask].astype(float)
    y = (ds["label"][mask] == 1).astype(int)
    days = S.day_of(ds["t_entry"][mask].astype(np.int64))
    out = {"label": label, "trades": int(len(r)), "avg_r_all": float(r.mean()), "models": {}}
    filters = {m: (pr[m] >= fit["threshold"][m]) for m in list(MODELS) + ["ensemble", "stacking"] if m in pr and fit["threshold"].get(m) is not None}
    filters["lightgbm_without_garch_hmm"] = pr["lightgbm_without_garch_hmm"] >= fit["threshold"].get("lightgbm", 1.0) if fit["threshold"].get("lightgbm") else None
    filters["expected_net_r_above_0"] = pr["pred_net_r"] > 0
    filters["isoforest_skip_unusual"] = pr["anomaly"] < fit["anomaly_cut"]
    for m, keep in filters.items():
        if keep is None:
            continue
        rec: dict = {"kept_share": float(keep.mean())}
        if keep.sum() >= 5:
            d = St.diff_bootstrap(r[keep], days[keep], r, days, seed=seed)
            rec.update({"avg_r_kept": float(r[keep].mean()), "improvement": d["diff"], "improvement_ci90": d["ci"], "p": d["p"]})
        if m in pr and m not in ("expected_net_r_above_0", "isoforest_skip_unusual"):
            rec["scores"] = scores(pr[m], y)
        out["models"][m] = rec
    if "ensemble" in pr and len(r) >= 100:
        edges = np.quantile(pr["ensemble"], np.linspace(0, 1, 11))
        k = np.clip(np.searchsorted(edges, pr["ensemble"], side="right") - 1, 0, 9)
        out["deciles"] = [{"decile": int(d + 1), "trades": int((k == d).sum()), "p_mean": float(pr["ensemble"][k == d].mean()),
                           "target_rate": float(y[k == d].mean()), "avg_r": float(r[k == d].mean())} for d in range(10) if (k == d).any()]
    from scipy.stats import spearmanr
    if len(r) > 20:
        out["regression_ic"] = {"net_r": float(spearmanr(pr["pred_net_r"], r).correlation),
                                "mae_r": float(spearmanr(pr["pred_mae_r"], ds["mae_r"][mask]).correlation),
                                "bars": float(spearmanr(pr["pred_bars"], ds["bars"][mask]).correlation)}
    return out
