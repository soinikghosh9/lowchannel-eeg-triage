"""Do the published increments depend on which protocol phase the analysed windows came from?

The 24 windows per recording were drawn from the whole CAUEEG file, ignoring its event track. Those
files hold eyes-closed, eyes-open and photic-stimulation phases. If the share of windows inside
photic stimulation differs by diagnosis, part of the EEG score could be protocol, not physiology.

This re-extracts features from the same ICA-cleaned cache with the same window grid, rejection
threshold and per-recording seed, changing only which windows are eligible:
    paper      any window (must reproduce the cached features)
    nophotic   no sample inside photic stimulation
    prephotic  ends before the first photic onset
    ec         eyes closed, outside photic stimulation
Every contrast is scored on identical recordings (all arms reach the window quota).

    python experiments/e39_eye_state_audit.py
Out: outputs/results/e39_eye_state_audit.json, outputs/cache/features_eye_state.npz
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eegbudget import budgets, evaluate as ev, features, montages, paths, spine  # noqa: E402

ARMS = ("paper", "nophotic", "prephotic", "ec")
MONTS = ("b19", "b4", "b2")
SF_EV = 200                      # CAUEEG event clock, samples per second
W = budgets.WINDOW_SAMPLES


def phases(serial, n):
    """Per-sample eye state (0 unknown, 1 closed, 2 open) and photic mask at the cache rate."""
    events = json.load(open(paths.DATASETS / "caueeg-dataset" / "event" / f"{serial}.json"))
    eye, photic = np.zeros(n, np.int8), np.zeros(n, bool)
    state, on, last = 0, False, 0
    for t, name in events + [[10 ** 9, "end"]]:
        t = min(int(t * budgets.SF_NATIVE / SF_EV), n)
        eye[last:t], photic[last:t], last = state, on, t
        name = name.lower()
        if name == "eyes closed":
            state = 1
        elif name == "eyes open":
            state = 2
        elif name.startswith("photic on"):
            on = True
        elif name.startswith("photic off"):
            on = False
        elif name == "paused":
            state, on = 0, False
    return eye, photic


def job(row):
    sid = row["subject"]
    x = np.load(row["npy"]).astype(np.float64)
    meta = json.load(open(str(row["npy"])[:-4] + ".json"))
    x = montages.reorder_to_canon(x, meta["channels"])
    eye, photic = phases(sid.split("_")[-1], x.shape[1])
    starts = np.arange(x.shape[1] // W) * W
    first = np.flatnonzero(photic)
    first = first[0] if len(first) else x.shape[1]
    has = np.array([photic[s:s + W].any() for s in starts])
    elig = {"paper": np.ones(len(starts), bool), "nophotic": ~has, "prephotic": starts + W <= first,
            "ec": np.array([(eye[s:s + W] == 1).all() for s in starts]) & ~has}
    out = {"subject": sid, "has_photic": bool(photic.any())}
    feats = np.full((len(ARMS), len(MONTS), len(features.NAMES)), np.nan)
    for i, arm in enumerate(ARMS):
        idx = starts[elig[arm]]
        sub = np.concatenate([x[:, s:s + W] for s in idx], 1) if len(idx) else x[:, :0]
        w, _ = budgets.select_windows(sub, subject=sid)
        ptp_ok = len(w) and np.ptp(w, axis=-1).max() <= budgets.PTP_REJECT_V
        out[f"n_{arm}"] = len(w) if ptp_ok else 0
        if arm == "paper":
            ptp = np.array([np.ptp(x[:, s:s + W], axis=-1).max() for s in starts])
            ok = np.flatnonzero(ptp <= budgets.PTP_REJECT_V)
            import hashlib
            rng = np.random.default_rng(int(hashlib.md5(sid.encode()).hexdigest()[:8], 16))
            ch = np.sort(rng.choice(ok, budgets.QUOTA, replace=False)) if len(ok) > budgets.QUOTA else ok
            out["photic_share"] = float(has[ch].mean()) if len(ch) else np.nan
            out["open_share"] = float(np.mean([(eye[starts[c]:starts[c] + W] == 2).mean() for c in ch])) \
                if len(ch) else np.nan
        if len(w) < budgets.QUOTA:
            continue
        for j, m in enumerate(MONTS):
            M = montages.ALL[m]
            feats[i, j] = features.subject_features(
                np.stack([montages.apply_montage(q, M) for q in w]), budgets.SF_NATIVE, M)
    return out, feats


def _cv(X, y):
    return ev.cv_scores(X, y)[0]


def contrast(df, name):
    y = (df["label"] != "CN").to_numpy()
    keep = {"screening": np.ones(len(df), bool), "dementia": (df["label"] != "MCI").to_numpy(),
            "mci": df["label"].isin(["CN", "MCI"]).to_numpy()}[name]
    return keep, y.astype(int)


def main():
    paths.ensure_dirs()
    sp = spine.load()
    sp = sp[(sp["cohort"] == "CAUEEG") & sp["label"].isin(["CN", "MCI", "AD", "FTD", "VAD"])]
    t0, rows, F = time.time(), [], []
    with Pool(12) as pool:
        for o, f in pool.imap_unordered(job, sp[["subject", "npy"]].to_dict("records"), chunksize=4):
            rows.append(o)
            F.append(f)
    d = pd.DataFrame(rows)
    d["ix"] = np.arange(len(d))
    d = d.merge(sp[["subject", "label", "age", "subtype"]], on="subject").sort_values("subject").reset_index(drop=True)
    F = np.stack(F)[d["ix"]]
    np.savez(paths.CACHE / "features_eye_state.npz", X=F, subjects=d["subject"].to_numpy(str),
             arms=ARMS, montages=MONTS, names=features.NAMES)

    z = np.load(paths.CACHE / "features.npz", allow_pickle=True)
    at = {s: i for i, s in enumerate(map(str, z["subjects"]))}
    keys = list(map(str, z["keys"]))
    ref = np.stack([z["X"][keys.index(f"{m}|256|f32|full")][[at[s] for s in d["subject"]]] for m in MONTS], 1)
    rep = {"n": len(d), "seconds": round(time.time() - t0),
           "max_abs_diff_from_published_features": float(np.nanmax(np.abs(F[:, 0] - ref))),
           "recordings_reaching_quota": {a: int((d[f"n_{a}"] >= budgets.QUOTA).sum()) for a in ARMS},
           "phase_by_group": {g: {"n": len(q), "has_photic": float(q["has_photic"].mean()),
                                  "photic_share": float(q["photic_share"].mean()),
                                  "open_share": float(q["open_share"].mean())}
                              for g, q in d.groupby(d["label"].replace({"AD": "DEM", "FTD": "DEM", "VAD": "DEM"}))},
           "short_recordings_windows": sorted(int(v) for v in z["n_windows"][[at[s] for s in d["subject"]]]
                                              if v < budgets.QUOTA),
           "controls_with_photic": {k: [int(q["has_photic"].sum()), len(q)] for k, q in
                                    d[d["label"] == "CN"].assign(smi=lambda t: t["subtype"].str.contains("smi"))
                                    .groupby("smi") for k in [{True: "complaint", False: "no_complaint"}[k]]},
           "contrasts": {}}
    for c in ("screening", "dementia", "mci"):
        keep, y_all = contrast(d, c)
        ps = d["photic_share"].to_numpy(float)
        res = {"full_sample": {}, "matched": {}}
        y, age = y_all[keep], d["age"].to_numpy(float)[keep]
        pa = _cv(age[:, None], y)
        pp = _cv(np.column_stack([age, ps[keep]]), y)
        dd = ev.delong_test(pp, pa, y)
        res["full_sample"] = {"n": int(keep.sum()), "auc_age": ev.auc(y, pa),
                              "auc_photic_share": ev.auc(y, ps[keep]),
                              "age_plus_photic_share_vs_age": dd}
        full = keep & np.all([d[f"n_{a}"] >= budgets.QUOTA for a in ARMS[:3]], axis=0)
        for tag, arms, k in (("matched", ARMS[:3], full), ("matched_ec", ARMS, full & (d["n_ec"] >= budgets.QUOTA))):
            k = np.asarray(k)
            y, age = y_all[k], d["age"].to_numpy(float)[k]
            pa = _cv(age[:, None], y)
            r = {"n": int(k.sum()), "cases": int(y.sum()), "auc_age": ev.auc(y, pa)}
            for j, m in enumerate(MONTS):
                sc = {}
                for i, a in enumerate(ARMS):
                    if a not in arms:
                        continue
                    X = F[k, i, j]
                    X = X[:, np.isfinite(X).all(0)]
                    sc[a] = _cv(np.column_stack([X, age]), y)
                    r[f"{m}|{a}"] = {"auc_eeg": ev.auc(y, _cv(X, y)), "increment": ev.delong_test(sc[a], pa, y)}
                    if a == "paper":
                        base = sc[a]
                    else:
                        r[f"{m}|{a}"]["vs_paper_windows"] = ev.delong_test(sc[a], base, y)
            res[tag] = r
        # no photic phase in the file at all, and photic share added as a covariate to age
        k = keep & (d["n_paper"] >= budgets.QUOTA).to_numpy()   # short recordings have no features
        y, age = y_all[k], d["age"].to_numpy(float)[k]
        cov = np.column_stack([age, ps[k], d["has_photic"].to_numpy(float)[k]])
        pc = _cv(cov, y)
        for j, m in enumerate(MONTS):
            X = F[k, 0, j]
            X = X[:, np.isfinite(X).all(0)]
            res["full_sample"][f"{m}|increment_over_age_and_photic"] = ev.delong_test(
                _cv(np.column_stack([X, cov]), y), pc, y)
        # same pathway only: every recording kept here contains a photic phase
        k = keep & d["has_photic"].to_numpy() & (d["n_nophotic"] >= budgets.QUOTA).to_numpy()
        y, age = y_all[k], d["age"].to_numpy(float)[k]
        pa = _cv(age[:, None], y)
        res["photic_pathway_only"] = {"n": int(k.sum()), "controls": int((y == 0).sum()), "auc_age": ev.auc(y, pa)}
        for j, m in enumerate(MONTS):
            X = F[k, 1, j]
            X = X[:, np.isfinite(X).all(0)]
            res["photic_pathway_only"][f"{m}|nophotic_windows_increment"] = ev.delong_test(
                _cv(np.column_stack([X, age]), y), pa, y)
        rep["contrasts"][c] = res
    out = paths.RESULTS / "e39_eye_state_audit.json"
    out.write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=lambda v: round(float(v), 4)))


if __name__ == "__main__":
    main()
