"""XAI sanity check: cascading model-parameter randomisation (Adebayo et al., NeurIPS 2018).

    python xai_sanity_check.py                       # Tier-1 models, 16 common cases
    python xai_sanity_check.py --plot-only           # redraw figures from the CSV

Weights are re-initialised top-down: fusion/head first, then the backbone in
25% chunks (deepest blocks first). After every stage each attribution map is
recomputed for the SAME class sign as the trained model's prediction and compared
with the trained model's map (Spearman rank correlation of |map| and SSIM, 56x56).
A faithful method must lose that similarity quickly: if the map barely changes once the
weights are random, the method is showing image structure (edges, the lesion
outline), not what the model learned.

Outputs -> outputs_revision/sanity/: sanity_scores.csv, sanity_summary.csv,
fig_xai_sanity_curve.(png|pdf), fig_xai_sanity_example.(png|pdf)
"""
import argparse, json, os
import numpy as np, pandas as pd
import torch
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity
from skimage.transform import resize

from common_xai import find_runs, get_config, build_loaders, build_model, load_ema_weights, X  # offline patches
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from compare_all import SHORT, save

TIER1 = ["vit_early_fusion", "hybrid_vit_mlp", "gnn_maxvit", "davit_gated"]
METHODS = ["Grad-CAM", "Grad-CAM++", "Integrated Gradients", "Occlusion", "Attention (grad-rollout)"]
STAGES = ["trained", "head", "+25% backbone", "+50% backbone", "+75% backbone", "+100% backbone"]


def resettable(mod):
    return [m for m in mod.modules() if hasattr(m, "reset_parameters") and any(True for _ in m.parameters(recurse=False))]


def cascade(model):
    """Ordered list of module groups to re-initialise, top (output) to bottom (input)."""
    kids = list(model.named_children())
    sizes = {n: sum(p.numel() for p in c.parameters()) for n, c in kids}
    bb = max(sizes, key=sizes.get)                                  # the backbone = largest child
    head = [m for n, c in kids if n != bb for m in resettable(c)]
    body = resettable(dict(kids)[bb])[::-1]                         # deepest first
    q = np.array_split(np.arange(len(body)), 4)
    return [head] + [[body[i] for i in part] for part in q], bb


def prep(h):
    h = np.abs(np.asarray(h, float))
    h = resize(h, (56, 56), anti_aliasing=True)
    return h / (h.max() + 1e-12)


def sim(a, b):
    r = spearmanr(a.ravel(), b.ravel()).correlation
    return (0.0 if np.isnan(r) else float(r)), float(structural_similarity(a, b, data_range=1.0))


def run(a):
    runs = find_runs([a.runs], r".*__no_confirm__patient")
    ev = json.load(open(os.path.join(a.xai, "cases.json")))["eval"][: a.n_cases]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    csv = os.path.join(a.out, "sanity_scores.csv")
    done = set(pd.read_csv(csv).model) if os.path.exists(csv) else set()
    for name in TIER1:
        if name not in runs or name in done:
            continue
        d = runs[name]
        r = json.load(open(os.path.join(d, "results.json"), encoding="utf-8"))
        cfg = get_config(name, feature_set=r["feature_set"], data_root=a.data_root)
        _, _, te, meta_cols = build_loaders(cfg, dev)
        ds = te.dataset
        prob = np.load(os.path.join(d, "predictions.npz"))["test_prob"]
        model = load_ema_weights(build_model(name, len(meta_cols), cfg.img_size), os.path.join(d, "best.pt"), dev)
        spec = X.cam_spec(model)
        groups, bb = cascade(model)
        print(f"{name}: backbone='{bb}', head modules={len(groups[0])}, "
              f"backbone modules={sum(map(len, groups[1:]))}", flush=True)
        torch.manual_seed(0)
        ref, rows, ex = {}, [], {}
        for st, stage in enumerate(STAGES):
            if st > 0:
                for m in groups[st - 1]:
                    m.reset_parameters()
            with X.frozen(model):
                for c, i in enumerate(ev):
                    im, mt, _ = X._case_tensors(ds, int(i), dev)
                    s = 1.0 if prob[i] >= r["threshold"] else -1.0
                    mp, _ = X.explain_case(model, im, mt, s, cfg, spec, fast=True)
                    for meth in METHODS:
                        if meth not in mp:
                            continue
                        h = prep(mp[meth])
                        if st == 0:
                            ref[(c, meth)] = h
                        rho, ss = sim(ref[(c, meth)], h)
                        rows.append(dict(model=name, method=meth, stage=st, case=c, spearman=rho, ssim=ss))
                        if c == 0:
                            ex.setdefault(meth, []).append(h)
            print(f"   stage {st} ({stage}) done", flush=True)
        np.savez_compressed(os.path.join(a.out, f"example_{name}.npz"), raw=ds.raw(int(ev[0])),
                            **{m: np.stack(v) for m, v in ex.items()})
        pd.DataFrame(rows).to_csv(csv, mode="a", header=not os.path.exists(csv), index=False)
        del model; torch.cuda.empty_cache()


def plot(a):
    df = pd.read_csv(os.path.join(a.out, "sanity_scores.csv"))
    g = df.groupby(["method", "stage"]).agg(rho=("spearman", "mean"), rho_se=("spearman", "sem"),
                                             ssim=("ssim", "mean"), ssim_se=("ssim", "sem")).reset_index()
    col = {"Grad-CAM": "#d95f02", "Grad-CAM++": "#e6ab02", "Integrated Gradients": "#1b9e77",
           "Occlusion": "#7570b3", "Attention (grad-rollout)": "#e7298a"}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharex=True)
    for ax, k, lab in ((axs[0], "rho", "Spearman rank corr. with trained map"), (axs[1], "ssim", "SSIM with trained map")):
        for m, sub in g.groupby("method"):
            ax.errorbar(sub.stage, sub[k], yerr=sub[k + "_se"], marker="o", ms=3, capsize=2, color=col.get(m), label=m)
        ax.set_xticks(range(len(STAGES))); ax.set_xticklabels(STAGES, rotation=30, ha="right", fontsize=6)
        ax.set_ylabel(lab, fontsize=7); ax.axhline(0, color="grey", lw=.5); ax.spines[["top", "right"]].set_visible(False)
    axs[0].legend(fontsize=5.5, frameon=False)
    fig.suptitle("Cascading parameter randomisation (Tier-1 models, mean $\\pm$ s.e.)", fontsize=8)
    save(fig, a.out, "fig_xai_sanity_curve")
    ex = os.path.join(a.out, "example_vit_early_fusion.npz")
    if os.path.exists(ex):
        z = np.load(ex); meths = [m for m in METHODS if m in z.files]
        fig, axs = plt.subplots(len(meths), len(STAGES) + 1, figsize=(7.2, 1.25 * len(meths)))
        for r_, m in enumerate(meths):
            axs[r_, 0].imshow(z["raw"]); axs[r_, 0].set_ylabel(m.replace(" (grad-rollout)", "\nrollout"), fontsize=6)
            for s_, h in enumerate(z[m]):
                axs[r_, s_ + 1].imshow(h, cmap="inferno", vmin=0, vmax=1)
                if r_ == 0: axs[r_, s_ + 1].set_title(STAGES[s_], fontsize=6)
            for ax in axs[r_]: ax.set_xticks([]); ax.set_yticks([])
        axs[0, 0].set_title("Input", fontsize=6)
        fig.suptitle(f"{SHORT['vit_early_fusion']}: maps as weights are randomised top-down", fontsize=8)
        save(fig, a.out, "fig_xai_sanity_example")
    last = df[df.stage == df.stage.max()].groupby("method")[["spearman", "ssim"]].mean()
    head = df[df.stage == 1].groupby("method")[["spearman", "ssim"]].mean()
    s = pd.concat({"after_head": head, "fully_random": last}, axis=1).round(3)
    s["passes(rho<0.3)"] = s[("fully_random", "spearman")] < 0.3
    s.to_csv(os.path.join(a.out, "sanity_summary.csv")); print(s.to_string())
    print(df[df.stage == df.stage.max()].groupby(["model", "method"]).spearman.mean().unstack().round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="outputs_revision")
    ap.add_argument("--xai", default="outputs_revision/common_xai")
    ap.add_argument("--data-root", default="../../data_patient")
    ap.add_argument("--out", default="outputs_revision/sanity")
    ap.add_argument("--n-cases", type=int, default=16)
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if not a.plot_only:
        run(a)
    plot(a)
