"""External validation on HAM10000 (no retraining: frozen checkpoints, frozen threshold/temperature).

    python external_eval.py --ham-root /kaggle/input/skin-cancer-mnist-ham10000 \
        --data-root ../../data --runs outputs_revision --out outputs_external
    python external_eval.py --report --csv outputs_external/external_results.csv [more csvs] --out outputs_external

LEAKAGE CONTROL. ISIC-2019 contains HAM10000, so 1,910 ISIC-DICM-17K images ARE HAM10000
images. Every HAM image whose image_id appears anywhere in ISIC-DICM-17K (train/val/test)
is removed, together with every other image of the same lesion_id (HAM has several images
per lesion). What remains is lesion-disjoint from all of our training data.

ENDPOINTS
  mel_vs_nv   melanoma vs melanocytic nevus  (primary: both classes have melanocytic=1,
              so the 'melanocytic' flag carries no label information here)
  mel_vs_all  melanoma vs every other HAM diagnosis (secondary: for the other diagnoses
              melanocytic=0 identifies them, which favours models that use that flag)
  histo       mel_vs_all restricted to histopathology-confirmed lesions
Threshold and temperature are the ones each model fitted on ITS OWN validation set.

METADATA MAPPING to the 24-column ISIC-DICM-17K schema
  age   -> age_scaled = clip((age-5)/80, 0, 1) and age_group_*   (missing: training median)
  sex   -> sex_{male,female,Unknown}
  site  -> anatom_site_general_* (HAM 'localization' grouped to ISIC general sites)
  dermoscope type: not recorded in HAM -> dermoscopic_type_Unknown
  history of melanoma: not recorded -> history_of_mm_No (the in-distribution majority value)
  melanocytic: from diagnosis (mel, nv -> 1), as in the ISIC archive
"""
import argparse, glob, json, os, re, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

SITE = {"abdomen": "anterior torso", "chest": "anterior torso", "trunk": "anterior torso",
        "back": "posterior torso", "face": "head/neck", "scalp": "head/neck", "ear": "head/neck",
        "neck": "head/neck", "lower extremity": "lower extremity", "foot": "lower extremity",
        "upper extremity": "upper extremity", "hand": "upper extremity", "acral": "palms/soles",
        "genital": "oral/genital"}


def ham_frame(ham_root, data_root):
    md = pd.read_csv(glob.glob(os.path.join(ham_root, "**", "HAM10000_metadata.csv"), recursive=True)[0])
    paths = {os.path.splitext(os.path.basename(p))[0]: os.path.relpath(p, ham_root)
             for p in glob.glob(os.path.join(ham_root, "**", "ISIC_*.jpg"), recursive=True)}
    md = md[md.image_id.isin(paths)].drop_duplicates("image_id").copy()
    ours = pd.concat([pd.read_csv(os.path.join(data_root, s, f"{s}.csv")) for s in ("train", "val", "test")])
    seen_lesions = set(md.loc[md.image_id.isin(set(ours.isic_id)), "lesion_id"])
    info = dict(ham_images=len(md), overlap_images=int(md.image_id.isin(set(ours.isic_id)).sum()),
                overlap_lesions=len(seen_lesions))
    md = md[~md.lesion_id.isin(seen_lesions)].reset_index(drop=True)
    info.update(kept_images=len(md), kept_lesions=int(md.lesion_id.nunique()), kept_mel=int((md.dx == "mel").sum()),
                kept_nv=int((md.dx == "nv").sum()))

    tmpl = pd.read_csv(os.path.join(data_root, "train", "train.csv"), nrows=5)
    df = pd.DataFrame(0.0, index=md.index, columns=list(tmpl.columns))
    df["isic_id"], df["image_fixed"] = md.image_id, md.image_id.map(paths)
    df["patient_id"] = md.lesion_id
    df["class"] = (md.dx == "mel").astype(int)
    tr = pd.read_csv(os.path.join(data_root, "train", "train.csv"))
    age = md.age.fillna(5 + 80 * tr.age_scaled.median())
    df["age_scaled"] = np.clip((age - 5) / 80, 0, 1)
    for lo, hi in ((0, 20), (21, 40), (41, 60), (61, 85)):
        df[f"age_group_{lo}-{hi}"] = ((age >= lo) & ((age <= hi) | (hi == 85))).astype(float)
    sex = md.sex.where(md.sex.isin(["male", "female"]), "Unknown")
    for s in ("male", "female", "Unknown"):
        df[f"sex_{s}"] = (sex == s).astype(float)
    site = md.localization.map(SITE).fillna("Unknown")
    for c in [c for c in tmpl.columns if c.startswith("anatom_site_general_")]:
        df[c] = (site == c.replace("anatom_site_general_", "")).astype(float)
    df["dermoscopic_type_Unknown"] = 1.0
    df["history_of_mm_No"], df["history_of_mm_Yes"] = 1.0, 0.0
    df["melanocytic"] = md.dx.isin(["mel", "nv"]).astype(float)
    return df, md, info


def metrics(y, p, thr, B=1000):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0); n = len(y); bs = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].min() != y[i].max(): bs.append(roc_auc_score(y[i], p[i]))
    yh = p >= thr
    sens, spec = (yh[y == 1]).mean(), (~yh[y == 0]).mean()
    bins = np.minimum((p * 15).astype(int), 14)
    ece = sum(abs(y[bins == b].mean() - p[bins == b].mean()) * (bins == b).mean() for b in range(15) if (bins == b).any())
    return dict(n=n, n_mel=int(y.sum()), auc=roc_auc_score(y, p), auc_lo=np.percentile(bs, 2.5),
                auc_hi=np.percentile(bs, 97.5), bal_acc=(sens + spec) / 2, sens=sens, spec=spec, ece=ece)


def evaluate(a):
    import torch
    from common_xai import get_config, build_model, load_ema_weights   # offline model building
    from data import build_cache, build_feature_list, CachedDataset, GPULoader, default_cache_dir
    from engine import predict, sigmoid
    os.makedirs(a.out, exist_ok=True)
    df, md, info = ham_frame(a.ham_root, a.data_root)
    json.dump(info, open(os.path.join(a.out, "ham_dedup.json"), "w"), indent=1)
    print("HAM10000 after lesion-level de-duplication:", info, flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    csv = os.path.join(a.out, "external_results.csv")
    done = set(pd.read_csv(csv).run) if os.path.exists(csv) else set()
    tr = pd.read_csv(os.path.join(a.data_root, "train", "train.csv"), nrows=5)
    subsets = {"mel_vs_nv": md.dx.isin(["mel", "nv"]).values, "mel_vs_all": np.ones(len(md), bool),
               "histo": (md.dx_type == "histo").values}
    arr = vig = None
    runs = sorted({os.path.dirname(f) for r in a.runs for f in glob.glob(os.path.join(r, "**", "best.pt"), recursive=True)
                   if re.fullmatch(a.match, os.path.basename(os.path.dirname(f)))})
    print(f"{len(runs)} runs to evaluate ({len(done)} already done)", flush=True)
    for d in runs:
        run = os.path.basename(d)
        if run in done:
            continue
        r = json.load(open(os.path.join(d, "results.json"), encoding="utf-8"))
        name, fs = r["model_name"], r["feature_set"]
        cfg = get_config(name, feature_set=fs, data_root=a.data_root)
        if arr is None:
            arr, vig = build_cache(a.ham_root, df.image_fixed.tolist(), a.cache or default_cache_dir(cfg),
                                   "ham_ext", cfg.img_size)
        cols = build_feature_list(tr, fs)
        dd = df.copy()
        if not cols:
            dd["__zero__"] = 0.0; cols = ["__zero__"]
        ds = CachedDataset(dd, arr, vig, cols, cfg.mean, cfg.std)
        model = load_ema_weights(build_model(name, len(cols), cfg.img_size), os.path.join(d, "best.pt"), dev)
        loader = GPULoader(ds, a.batch, False, cfg, dev)
        logits, y = predict(model, loader, dev, cfg, cfg.channels_last and dev.type == "cuda", tta=not a.no_tta)
        p = sigmoid(logits / r.get("temperature", 1.0)); y = y.astype(int)
        np.savez_compressed(os.path.join(a.out, f"ext_{run}.npz"), prob=p, y=y, image_id=md.image_id.values)
        rows = [dict(run=run, model=name, feature_set=fs, subset=k, internal_auc=r["test"]["auc"],
                     **metrics(y[m], p[m], r["threshold"])) for k, m in subsets.items()]
        pd.DataFrame(rows).to_csv(csv, mode="a", header=not os.path.exists(csv), index=False)
        print(f"{run:52s} internal {r['test']['auc']:.4f} | HAM mel-vs-nv {rows[0]['auc']:.4f} "
              f"mel-vs-all {rows[1]['auc']:.4f}", flush=True)
        del model; torch.cuda.empty_cache()


def report(a):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr
    from compare_all import SHORT, save
    os.makedirs(a.out, exist_ok=True)
    D = pd.concat([pd.read_csv(c) for c in a.csv]).drop_duplicates(["run", "subset"], keep="last")
    D.to_csv(os.path.join(a.out, "external_all.csv"), index=False)
    P = D[D.subset == "mel_vs_nv"].copy()
    P["Model"] = P.model.map(lambda m: SHORT.get(m, m)) + P.feature_set.map(
        {"no_confirm": "", "image_only": " [image only]", "no_melanocytic": " [no melanocytic]"}).fillna("") \
        + P.run.str.extract(r"(_s\d)$")[0].fillna("")
    P["drop"] = P.auc - P.internal_auc
    main = P[(P.feature_set == "no_confirm") & P.run.str.endswith("__patient")].sort_values("auc", ascending=False)
    rho = spearmanr(main.internal_auc, main.auc).correlation if len(main) > 2 else float("nan")
    out = {"spearman_internal_vs_external": rho, "median_drop": float(main["drop"].median()) if len(main) else None}
    with open(os.path.join(a.out, "table_external.tex"), "w", encoding="utf-8") as f:
        f.write("\\begin{table}[t]\\centering\\footnotesize\n\\caption{External validation on HAM10000 "
                "(lesion-disjoint, melanoma vs.\\ nevus). Internal = patient-disjoint ISIC-DICM-17K test.}"
                "\\label{tab:external}\n\\begin{tabular}{lcccc}\\toprule\n"
                "Model & Internal AUC & HAM AUC [95\\% CI] & $\\Delta$ & Bal.Acc\\\\\\midrule\n")
        for r in P.sort_values("auc", ascending=False).itertuples():
            f.write(f"{r.Model.replace('&', chr(92) + '&')} & {r.internal_auc:.3f} & {r.auc:.3f} "
                    f"[{r.auc_lo:.3f}--{r.auc_hi:.3f}] & {r.drop:+.3f} & {r.bal_acc:.3f}\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n\\end{table}\n")
    if len(main):
        fig, ax = plt.subplots(figsize=(3.6, 3.4))
        ax.scatter(main.internal_auc, main.auc, s=14, color="#2c3e50")
        for r in main.itertuples():
            ax.annotate(r.Model, (r.internal_auc, r.auc), fontsize=5, xytext=(3, 2), textcoords="offset points")
        lo = min(main.internal_auc.min(), main.auc.min()) - .01
        ax.plot([lo, 1], [lo, 1], "--", color="grey", lw=.7)
        ax.set_xlabel("Internal AUC (patient-disjoint test)"); ax.set_ylabel("External AUC (HAM10000, mel vs nv)")
        ax.set_title(f"Internal vs external (Spearman $\\rho$={rho:.2f})", fontsize=8)
        save(fig, a.out, "fig_external_shift")
    for key, models in (("metadata_variants", ["vit_early_fusion", "gnn_maxvit", "davit_gated"]),
                        ("pretraining", ["vit_early_fusion", "clip_early_fusion", "monet_early_fusion"])):
        sub = P[P.model.isin(models) & P.run.str.endswith("__patient")]
        out[key] = sub[["run", "internal_auc", "auc", "auc_lo", "auc_hi", "bal_acc"]].round(4).to_dict("records")
    json.dump(out, open(os.path.join(a.out, "external_summary.json"), "w"), indent=1, default=float)
    print(P.sort_values("auc", ascending=False)[["Model", "internal_auc", "auc", "auc_lo", "auc_hi", "drop", "bal_acc"]]
          .round(4).to_string(index=False))
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, list)}, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ham-root")
    ap.add_argument("--data-root", default=os.path.join(HERE, "..", "..", "data"))
    ap.add_argument("--runs", nargs="+", default=[os.path.join(HERE, "outputs_revision")])
    ap.add_argument("--match", default=r".*__patient")
    ap.add_argument("--out", default=os.path.join(HERE, "outputs_external"))
    ap.add_argument("--cache", default="")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--csv", nargs="*", default=[])
    a = ap.parse_args()
    report(a) if a.report else evaluate(a)
