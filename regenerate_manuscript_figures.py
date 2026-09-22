"""Regenerate manuscript figures from archived observations; no new trials are run."""
from pathlib import Path
import argparse, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def regenerate(archive, output):
    output.mkdir(parents=True, exist_ok=True)
    inputs = [archive / f"experiment_{i}" / f"exp{i}_results.npz" for i in (1,2,3)]
    a1, a2, a3 = [np.load(p, allow_pickle=False) for p in inputs]
    deltas = a1["delta_noise"]
    mean_dg = a1["d_grass"]
    cd_list = a1["closure_mean_square"]
    slope = np.polyfit(np.log10(deltas), np.log10(mean_dg), 1)[0]
    # Figure 1
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    ax1.loglog(deltas, mean_dg, "o-", color="tab:blue", lw=2, ms=8)
    ax1.loglog(deltas, [mean_dg[0] * (d_ / deltas[0]) for d_ in deltas],
               "--", color="gray", alpha=.5, label="slope 1 reference")
    ax1.set_xlabel(r"Noise scale $\delta_{\mathrm{noise}}$", fontsize=12)
    ax1.set_ylabel(r"$d_{\mathrm{Grass}}(\hat{\mathfrak{g}}, \mathfrak{g})$", fontsize=12)
    ax1.set_title(f"Grassmannian distance  (slope = {slope:.2f})")
    ax1.legend(); ax1.grid(True, alpha=.3)

    ax2.loglog(deltas, cd_list, "s-", color="tab:orange", lw=2, ms=8)
    ax2.set_xlabel(r"Noise scale $\delta_{\mathrm{noise}}$", fontsize=12)
    ax2.set_ylabel(r"Mean square $\widehat{\mathcal{C}}_{\mathrm{avg}}$", fontsize=12)
    ax2.set_title("Full mean-square closure residual"); ax2.grid(True, alpha=.3)
    fig.suptitle("Experiment 1: Stability Analysis -- so(16)", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(output / "exp1_stability.png", dpi=150, bbox_inches="tight"); plt.close()

    gammas, d_scs = a2["gamma"], a2["e_SC"]
    inv_gammas = 1 / gammas
    slope = np.polyfit(np.log10(inv_gammas), np.log10(d_scs), 1)[0]
    # Figure 2
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    ax1.loglog(gammas, d_scs, "o-", color="tab:red", lw=2, ms=8)
    ax1.set_xlabel(r"$\gamma$", fontsize=12)
    ax1.set_ylabel(r"$e_{\mathrm{SC}}$", fontsize=12)
    ax1.set_title(r"$e_{\mathrm{SC}}$ vs $\gamma$"); ax1.grid(True, alpha=.3)

    ax2.loglog(inv_gammas, d_scs, "o-", color="tab:red", lw=2, ms=8)
    x_fit = np.logspace(np.log10(min(inv_gammas)), np.log10(max(inv_gammas)), 50)
    ax2.loglog(x_fit, d_scs[0] * (x_fit / inv_gammas[0]) ** slope,
               "--", color="gray", alpha=.5, label=f"slope = {slope:+.2f}")
    ax2.set_xlabel(r"$1/\gamma$", fontsize=12)
    ax2.set_ylabel(r"$e_{\mathrm{SC}}$", fontsize=12)
    ax2.set_title(f"Fitted slope = {slope:+.2f}")
    ax2.legend(); ax2.grid(True, alpha=.3)
    fig.suptitle("Experiment 2: Spectral Gap Dependence -- so(8)", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(output / "exp2_spectral_gap.png", dpi=150, bbox_inches="tight"); plt.close()

    lie_closure = {k:a3["mean_square_"+k].tolist() for k in ("so","sl")}
    non_lie_closure = {k:a3["mean_square_"+k].tolist() for k in ("random","symmetric","mixture","perturbed_lie","near_lie")}
    tau = float(a3["tau"])
    # Figure 3 (3-panel)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # (a) Distribution
    ax = axes[0]
    lie_c = [c for a in lie_closure for c in lie_closure[a]]
    easy_c = [c for t in ["random", "symmetric"] if t in non_lie_closure
              for c in non_lie_closure[t]]
    adv_c = [c for t in ["mixture", "perturbed_lie", "near_lie"] if t in non_lie_closure
             for c in non_lie_closure[t]]
    all_c = lie_c + easy_c + adv_c
    bins = np.logspace(np.log10(min(all_c) * 0.5), np.log10(max(all_c) * 2), 30)
    ax.hist(lie_c, bins=bins, alpha=0.7, label="Perturbed references", color="blue")
    ax.hist(easy_c, bins=bins, alpha=0.7, label="Random subspaces", color="red")
    ax.hist(adv_c, bins=bins, alpha=0.7, label="Modified bases", color="orange")
    ax.axvline(tau, color="green", ls="--", lw=2, label=rf"$t_{{\mathrm{{MC}}}} = {tau:.2e}$")
    ax.set_xscale("log")
    ax.set(xlabel=r"$\widehat{\mathcal{C}}_{\mathrm{MC}}$", ylabel="Count",
           title="(a) Sampled mean-square residuals")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    # (b) Separation curve
    ax = axes[1]
    thresholds = np.logspace(np.log10(min(all_c) * 0.5), np.log10(max(all_c) * 2), 200)
    all_labels = [1]*len(lie_c) + [0]*len(easy_c) + [0]*len(adv_c)
    all_vals = lie_c + easy_c + adv_c
    tpr_curve = [sum(1 for v, l in zip(all_vals, all_labels) if l == 1 and v <= t) / max(1, sum(all_labels))
                 for t in thresholds]
    fpr_curve = [sum(1 for v, l in zip(all_vals, all_labels) if l == 0 and v <= t) / max(1, len(all_labels) - sum(all_labels))
                 for t in thresholds]
    ax.plot(thresholds, tpr_curve, "b-", lw=2, label="Reference fraction")
    ax.plot(thresholds, fpr_curve, "r-", lw=2, label="Comparison fraction")
    ax.axvline(tau, color="green", ls="--", lw=2)
    ax.set_xscale("log")
    ax.set(xlabel=r"Retrospective threshold $t_{\mathrm{MC}}$", ylabel="Rate", title="(b) Separation Curve")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    # (c) Box plot
    ax = axes[2]
    cats = ["so", "sl", "random", "symmetric", "mixture", "perturbed_lie", "near_lie"]
    cat_labels = ["so\n(ref.)", "sl\n(ref.)", "random", "symm.",
                  "1\nchanged", "5\nchanged", "3\nchanged"]
    data = [lie_closure.get(c, non_lie_closure.get(c, [])) for c in cats]
    bp = ax.boxplot(data)
    ax.set_xticks(np.arange(1, len(cat_labels)+1))
    ax.set_xticklabels(cat_labels, fontsize=8)
    ax.axhline(tau, color="green", ls="--", lw=2)
    ax.set_yscale("log")
    ax.set(ylabel=r"$\widehat{\mathcal{C}}_{\mathrm{MC}}$", title="(c) Residuals by class")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(output / "exp3_closure_residuals.png", dpi=300, bbox_inches="tight"); plt.close()

    record = {"operation":"replot archived observations; no data resampling", "archive":str(archive),
              "inputs":[str(p.relative_to(archive)) for p in inputs],
              "outputs":[p.name for p in sorted(output.glob("*.png"))],
              "numpy":np.__version__, "matplotlib":matplotlib.__version__,
              "observations":{str(p.name):{k:a[k].tolist() for k in a.files} for p,a in zip(inputs,(a1,a2,a3))}}
    (output/"figure_provenance.json").write_text(json.dumps(record,indent=2)+"\n")

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,default=Path(__file__).resolve().parent/"data"/"paper")
    parser.add_argument("--output",type=Path,default=Path("regenerated_figures"))
    args=parser.parse_args()
    regenerate(args.archive.resolve(),args.output.resolve())
