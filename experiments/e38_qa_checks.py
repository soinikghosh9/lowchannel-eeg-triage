"""Four checks prompted by expected questions at the NeurIPS 2026 poster. Exploratory; none changes a
number in the paper.

1. Equivalence (CAUEEG). Is T5 T6 O1 O2 (b4) equivalent to all 19 (b19)? Two one-sided tests at
   alpha 0.05 = the 90% DeLong interval of the paired AUC difference lying inside +/- margin.
   Margins 0.02 and 0.03, both reported. EEG alone and EEG + age, screening and dementia.
2. A stronger free baseline (external cohorts; CAUEEG publishes no sex). Within-cohort CV on the
   dementia contrast, as e37: increment of 17-marker EEG over age, over age + sex, and on BrainLat
   over age + sex + education.
3. A cognitive-test baseline (ds004504, the only cohort releasing MMSE). MMSE helped define the
   diagnoses, so this is circular by construction and reported only as such.
4. Frontal add-on for FTD (ds004504 + BrainLat). Within-cohort CV: b4 + Fp1 Fp2 and b4 + F7 F8,
   against b4 and b19, for FTD vs controls and, as a harm check, AD vs controls. Pooled across the two
   cohorts by fixed-effect inverse-variance weighting of DeLong differences.

    py experiments/e38_qa_checks.py
Out: outputs/results/e38_qa_checks.json
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eegbudget import budgets, paths, spine  # noqa: E402
from eegbudget import evaluate as ev  # noqa: E402
from eegbudget.degrade import apply_budget  # noqa: E402
from eegbudget.features import NAMES, subject_features  # noqa: E402
from eegbudget.montages import ALL, _m, apply_montage, reorder_to_canon  # noqa: E402

SMOKE = "--smoke" in sys.argv
REPEATS = 2 if SMOKE else 20
MARGINS = (0.02, 0.03)
CORE = ["T5", "T6", "O1", "O2"]
ADDONS = {"b4_fp": _m("b4_fp", CORE + ["Fp1", "Fp2"]), "b4_f78": _m("b4_f78", CORE + ["F7", "F8"])}


def _tost(a, b, y):
    t = ev.delong_test(a, b, y)
    lo90, hi90 = t["diff"] - 1.645 * t["se"], t["diff"] + 1.645 * t["se"]
    return {"diff": t["diff"], "ci95": t["ci"], "ci90": [lo90, hi90], "p_diff": t["p"],
            "equivalent": {str(m): bool(-m < lo90 and hi90 < m) for m in MARGINS},
            "p_tost": {str(m): float(max(norm.sf((t["diff"] + m) / t["se"]),
                                         norm.cdf((t["diff"] - m) / t["se"]))) for m in MARGINS}}


def equivalence():
    d = np.load(paths.CACHE / "features.npz", allow_pickle=True)
    keys = [str(k) for k in d["keys"]]
    si = {s: i for i, s in enumerate(d["subjects"])}
    df = spine.load()
    base = df[(df.cohort == "CAUEEG") & df.age.notna() & (df.in_screening == 1)]
    tasks = {"screening": {"AD", "FTD", "MCI", "VAD"}, "dementia": {"AD", "FTD", "VAD"}}
    out = {}
    for task, pos in tasks.items():
        rows = base[base.label.isin(pos | {"CN"})]
        ix = np.array([si[s] for s in rows.subject])
        y = rows.label.isin(pos).to_numpy().astype(int)
        age = rows.age.to_numpy(float)[:, None]
        reps = 2 if SMOKE else 5          # the paper's 5 x 5 CV
        sc = {}
        for m in ("b4", "b19"):
            X = d["X"][keys.index(f"{m}|256|f32|full")][ix]
            sc[f"{m}_eeg"] = ev.cv_scores(X, y, repeats=reps)[0]
            sc[f"{m}_both"] = ev.cv_scores(np.column_stack([X, age]), y, repeats=reps)[0]
        out[task] = {"n": int(len(y)),
                     "eeg_alone_b4_vs_b19": _tost(sc["b4_eeg"], sc["b19_eeg"], y),
                     "eeg_plus_age_b4_vs_b19": _tost(sc["b4_both"], sc["b19_both"], y),
                     "auc": {k: float(ev.auc(y, v)) for k, v in sc.items()}}
        r = out[task]["eeg_alone_b4_vs_b19"]
        print(f"[equiv] {task}: b4-b19 EEG {r['diff']:+.3f} 90% [{r['ci90'][0]:+.3f}, "
              f"{r['ci90'][1]:+.3f}] equivalent {r['equivalent']}")
    return out


def _external():
    ext = np.load(paths.CACHE / "features_external.npz", allow_pickle=True)
    edf = pd.read_csv(paths.CACHE / "spine_external.csv")
    eidx = {s: i for i, s in enumerate(ext["subjects"])}
    edf = edf[(edf.excluded.fillna("") == "") & edf.age.notna() & edf.subject.isin(eidx)].copy()
    part = pd.read_csv(paths.DS004504_PARTICIPANTS, sep="\t").set_index("participant_id")
    ds = edf.cohort == "ds004504"
    edf.loc[ds, "sex"] = edf.loc[ds, "subject"].map(part["Gender"])
    edf["mmse"] = np.where(ds, edf.subject.map(part["MMSE"]), np.nan)
    edf["male"] = edf.sex.map({"M": 1.0, "F": 0.0, "m": 1.0, "f": 0.0})
    return ext, edf, eidx


def baselines(ext, edf, eidx):
    keys = [str(k) for k in ext["keys"]]
    X_all = ext["X"][keys.index("b19|256|f32|full")]
    cohorts = {"ds004504": {"AD", "FTD"}, "BrainLat": {"AD", "FTD"}, "P-ADIC": {"AD"}}
    out = {}
    for cohort, pos in cohorts.items():
        rows = edf[(edf.cohort == cohort) & edf.label.isin(pos | {"CN"}) & edf.male.notna()]
        ti = np.array([eidx[s] for s in rows.subject])
        y = rows.label.isin(pos).to_numpy().astype(int)
        X = X_all[ti]
        free = {"age": rows[["age"]].to_numpy(float),
                "age+sex": rows[["age", "male"]].to_numpy(float)}
        if cohort == "BrainLat" and rows.education.notna().all():
            free["age+sex+education"] = rows[["age", "male", "education"]].to_numpy(float)
        rec = {"n": int(len(y)), "n_case": int(y.sum()),
               "auc_sex_raw": float(ev.auc(y, rows.male.to_numpy(float))), "baselines": {}}
        for name, B in free.items():
            s_b = ev.cv_scores(B, y, folds=5, repeats=REPEATS)[0]
            s_bx = ev.cv_scores(np.column_stack([X, B]), y, folds=5, repeats=REPEATS)[0]
            t = ev.delong_test(s_bx, s_b, y)
            rec["baselines"][name] = {"auc_baseline": float(ev.auc(y, s_b)),
                                      "auc_plus_eeg": float(ev.auc(y, s_bx)),
                                      "inc": t["diff"], "ci": t["ci"], "p": t["p"]}
            print(f"[base] {cohort} n={len(y)} {name:18s} base {ev.auc(y, s_b):.3f} "
                  f"+EEG {ev.auc(y, s_bx):.3f} inc {t['diff']:+.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}]")
        out[cohort] = rec

    # MMSE, ds004504 only: circular by construction (MMSE informs the diagnosis).
    rows = edf[(edf.cohort == "ds004504") & edf.mmse.notna()]
    y = rows.label.isin({"AD", "FTD"}).to_numpy().astype(int)
    X = X_all[np.array([eidx[s] for s in rows.subject])]
    B = rows[["age", "mmse"]].to_numpy(float)
    s_b = ev.cv_scores(B, y, folds=5, repeats=REPEATS)[0]
    s_bx = ev.cv_scores(np.column_stack([X, B]), y, folds=5, repeats=REPEATS)[0]
    t = ev.delong_test(s_bx, s_b, y)
    out["ds004504_mmse"] = {"n": int(len(y)), "auc_mmse_raw": float(ev.auc(y, -rows.mmse.to_numpy(float))),
                            "auc_age_mmse_cv": float(ev.auc(y, s_b)),
                            "auc_age_mmse_eeg_cv": float(ev.auc(y, s_bx)),
                            "inc": t["diff"], "ci": t["ci"],
                            "mmse_mean": {l: float(g.mmse.mean()) for l, g in rows.groupby("label")},
                            "caveat": "circular: MMSE contributes to the clinical diagnosis"}
    print(f"[mmse] ds004504 MMSE alone AUC {out['ds004504_mmse']['auc_mmse_raw']:.3f}, "
          f"+EEG inc {t['diff']:+.3f}")
    return out


def _extract(rows, montages):
    X = np.full((len(montages), len(rows), len(NAMES)), np.nan)
    t0 = time.time()
    for i, (_, r) in enumerate(rows.iterrows()):
        meta = json.loads(Path(r.npy).with_suffix(".json").read_text())
        x = reorder_to_canon(np.load(r.npy).astype(np.float64), meta["channels"])
        w, _ = budgets.select_windows(x, subject=r.subject)
        if len(w) == 0:
            continue
        for k, m in enumerate(montages):
            deg, sf = apply_budget(apply_montage(w, m), budgets.SF_NATIVE, 256, None)
            X[k, i] = subject_features(deg, sf, m)
        if (i + 1) % 25 == 0:
            print(f"  extracted {i + 1}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
    return X


def _pool(diffs, ses):
    w = 1 / np.square(ses)
    d = float(np.sum(w * diffs) / w.sum())
    se = float(np.sqrt(1 / w.sum()))
    return {"diff": d, "ci": [d - 1.96 * se, d + 1.96 * se], "p": float(2 * norm.sf(abs(d / se)))}


def frontal_addon(ext, edf, eidx):
    keys = [str(k) for k in ext["keys"]]
    rows = edf[edf.cohort.isin(["ds004504", "BrainLat"]) & edf.label.isin({"AD", "FTD", "CN"})]
    rows = rows.reset_index(drop=True)
    if SMOKE:
        rows = rows.groupby(["cohort", "label"]).head(6).reset_index(drop=True)
    mons = [ALL["b4"]] + list(ADDONS.values())
    Xnew = _extract(rows, mons)
    ti = np.array([eidx[s] for s in rows.subject])
    cached_b4 = ext["X"][keys.index("b4|256|f32|full")][ti]
    ok = np.isfinite(cached_b4) & np.isfinite(Xnew[0])
    repro = float(np.max(np.abs(cached_b4[ok] - Xnew[0][ok]))) if ok.any() else np.nan
    print(f"[addon] b4 re-extraction vs cache, max |diff| = {repro:.2e}")
    feats = {"b4": Xnew[0], "b4_fp": Xnew[1], "b4_f78": Xnew[2],
             "b19": ext["X"][keys.index("b19|256|f32|full")][ti]}
    comps = [("b4_fp", "b4"), ("b4_f78", "b4"), ("b4_fp", "b4_f78"), ("b4_fp", "b19"),
             ("b4_f78", "b19"), ("b4", "b19")]
    out = {"b4_reextraction_max_abs_diff": repro, "contrasts": {}}
    for dx in ("FTD", "AD"):
        per, aucs = {}, {}
        for cohort in ("ds004504", "BrainLat"):
            sel = ((rows.cohort == cohort) & rows.label.isin({dx, "CN"})).to_numpy()
            y = (rows.label[sel] == dx).to_numpy().astype(int)
            sc = {}
            for m, F in feats.items():
                Xm = F[sel]
                good = np.isfinite(Xm).all(axis=0)
                sc[m] = ev.cv_scores(Xm[:, good], y, folds=5, repeats=REPEATS)[0]
            aucs[cohort] = {m: float(ev.auc(y, s)) for m, s in sc.items()}
            per[cohort] = {f"{a}_vs_{b}": ev.delong_test(sc[a], sc[b], y) for a, b in comps}
            per[cohort]["n"] = int(len(y))
        pooled = {}
        for a, b in comps:
            k = f"{a}_vs_{b}"
            pooled[k] = _pool(np.array([per[c][k]["diff"] for c in per]),
                              np.array([per[c][k]["se"] for c in per]))
        ph = ev.holm([pooled[f"{a}_vs_{b}"]["p"] for a, b in comps[:2]])
        for (a, b), p in zip(comps[:2], ph):
            pooled[f"{a}_vs_{b}"]["p_holm_addons"] = float(p)
        out["contrasts"][dx] = {"auc": aucs, "pooled": pooled,
                                "per_cohort": {c: {k: (v if isinstance(v, int) else
                                                       {"diff": v["diff"], "ci": v["ci"], "p": v["p"]})
                                                   for k, v in per[c].items()} for c in per}}
        for k, v in pooled.items():
            print(f"[addon] {dx} pooled {k:16s} {v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")
    return out


def main():
    paths.ensure_dirs()
    warnings.simplefilter("ignore")
    t0 = time.time()
    ext, edf, eidx = _external()
    res = {"smoke": SMOKE, "repeats_external": REPEATS,
           "equivalence": equivalence(),
           "baselines": baselines(ext, edf, eidx),
           "frontal_addon": frontal_addon(ext, edf, eidx)}
    res["elapsed_s"] = round(time.time() - t0, 1)
    name = "e38_qa_checks_SMOKE.json" if SMOKE else "e38_qa_checks.json"
    (paths.RESULTS / name).write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(f"wrote {paths.RESULTS / name}  ({res['elapsed_s']} s)")


if __name__ == "__main__":
    main()
