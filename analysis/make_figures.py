"""Figures for the lab report. Numbers are copied from the log/CSV files
(hq_logs/*.log, ijb*_ours_aligned.txt, tinyface_*.csv).
Run:  python make_figures.py      -> saves PNG files in the same folder."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATASETS = ["LFW", "CFP-FP", "CPLFW", "AgeDB-30", "CALFW", "CFP-FF"]

# ---- HQ verification accuracy, % (from hq_logs) ----
HQ = {
    "Pretrained":              [99.767, 96.771, 93.933, 97.350, 95.833, 99.871],
    "PETALface th=0.5":        [99.617, 96.314, 93.200, 96.767, 95.667, 99.771],
    "PETALface th=0.62":       [99.617, 96.386, 93.233, 96.367, 95.483, 99.800],
    "PETALface th=0.724":      [99.600, 96.471, 93.333, 96.367, 95.500, 99.786],
    "Pretrained noise10":      [99.717, 96.371, 93.350, 97.250, 95.900, 99.843],
    "PETALface noise10":       [99.633, 95.743, 92.950, 95.983, 95.567, 99.786],
    "PETALface noise25":       [99.400, 94.100, 90.983, 93.750, 94.550, 99.443],
}

# ---- IJB, TAR (%) at FAR (our PETALface ArcFace) ----
FAR = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
IJB = {
    "IJB-B": [41.54, 86.90, 93.64, 96.16, 97.99, 99.09],
    "IJB-C": [86.48, 92.45, 95.57, 97.41, 98.64, 99.30],
}

# ---- TinyFace closed-set identification, Rank-1/5/20 (%) ----
TINY = {
    "PETALface (ours, aligned)":      [40.32, 48.50, 55.55],
    "PETALface (authors' weights)":   [40.08, 48.04, 54.32],
    "Pretrained ArcFace":             [38.92, 46.11, 52.87],
    "Pretrained CosFace":             [38.22, 45.41, 51.53],
}

BLUE, ORANGE, AQUA, YELLOW, GRAY, INK = "#257de0", "#f47230", "#00b894", "#f2a600", "#666666", "#191919"
plt.rcParams.update({
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "axes.labelcolor": GRAY, "xtick.color": GRAY,
    "ytick.color": GRAY, "axes.titlecolor": INK, "axes.grid": True,
    "grid.color": "#e5e5e5", "axes.axisbelow": True,
})
x = np.arange(len(DATASETS))

# Figure 1: IQA threshold ablation (test time only), clean HQ
fig, ax = plt.subplots(figsize=(9, 5.2))
for key, c, off in [("PETALface th=0.5", BLUE, -0.22), ("PETALface th=0.62", ORANGE, 0),
                    ("PETALface th=0.724", AQUA, 0.22)]:
    ax.scatter(x + off, HQ[key], s=60, color=c, label=key, zorder=3,
               edgecolor="white", linewidth=1.5)
ax.scatter(x, HQ["Pretrained"], marker="_", s=900, color=INK, linewidth=2,
           label="Pretrained (no LoRA)", zorder=2)
ax.set_xticks(x); ax.set_xticklabels(DATASETS)
ax.set_ylim(92.5, 100.2); ax.set_ylabel("Verification accuracy, %")
ax.set_title("IQA threshold ablation on clean HQ test sets (test time only)", loc="left", fontsize=13)
ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
fig.tight_layout(); fig.savefig("fig1_threshold.png", dpi=170); plt.close()

# Figure 2: noise robustness, one panel per dataset
fig, axs = plt.subplots(2, 3, figsize=(10, 6), sharex=True)
labels = ["clean", "σ=10", "σ=25"]
for i, (a, d) in enumerate(zip(axs.ravel(), DATASETS)):
    pet = [HQ["PETALface th=0.5"][i], HQ["PETALface noise10"][i], HQ["PETALface noise25"][i]]
    pre = [HQ["Pretrained"][i], HQ["Pretrained noise10"][i]]   # σ=25 not run
    a.plot(range(3), pet, "-o", color=BLUE, lw=2, ms=7, markeredgecolor="white", label="PETALface")
    a.plot(range(2), pre, "-o", color=ORANGE, lw=2, ms=7, markeredgecolor="white", label="Pretrained")
    a.set_title(d, loc="left", fontsize=11)
    a.set_xticks(range(3)); a.set_xticklabels(labels)
axs[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
fig.supylabel("Accuracy, %", color=GRAY)
fig.suptitle("Robustness to Gaussian noise on HQ verification (σ=25 only for PETALface)",
             x=0.06, ha="left", fontsize=13)
fig.tight_layout(); fig.savefig("fig2_noise.png", dpi=170); plt.close()

# Figure 3: mean accuracy drop vs clean (points), averaged over 6 sets
fig, ax = plt.subplots(figsize=(6.5, 4.2))
mean = lambda k: float(np.mean(HQ[k]))
drops = [("Pretrained\nσ=10", mean("Pretrained noise10") - mean("Pretrained"), ORANGE),
         ("PETALface\nσ=10", mean("PETALface noise10") - mean("PETALface th=0.5"), BLUE),
         ("PETALface\nσ=25", mean("PETALface noise25") - mean("PETALface th=0.5"), BLUE)]
ax.bar(range(3), [d[1] for d in drops], color=[d[2] for d in drops], width=0.55)
for i, d in enumerate(drops):
    ax.text(i, d[1] - 0.06, f"{d[1]:+.2f}", ha="center", va="top", color=INK)
ax.set_xticks(range(3)); ax.set_xticklabels([d[0] for d in drops])
ax.axhline(0, color="#999999", lw=1); ax.set_ylim(-1.9, 0.2)
ax.set_ylabel("Change vs clean, points")
ax.set_title("Mean accuracy change under noise (6 HQ sets)", loc="left", fontsize=12)
fig.tight_layout(); fig.savefig("fig3_noise_drop.png", dpi=170); plt.close()

# Figure 4: TinyFace Rank-1/5/20
fig, ax = plt.subplots(figsize=(9, 4.6))
cols = [BLUE, ORANGE, AQUA, YELLOW]
w = 0.2
for j, (name, vals) in enumerate(TINY.items()):
    ax.bar(np.arange(3) + (j - 1.5) * w, vals, width=w - 0.02, color=cols[j], label=name)
ax.set_xticks(range(3)); ax.set_xticklabels(["Rank-1", "Rank-5", "Rank-20"])
ax.set_ylabel("Identification rate, %"); ax.set_ylim(0, 65)
ax.set_title("TinyFace closed-set identification (our test setup)", loc="left", fontsize=13)
ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.tight_layout(); fig.savefig("fig4_tinyface.png", dpi=170); plt.close()

# Figure 5: IJB TAR vs FAR
fig, ax = plt.subplots(figsize=(7, 4.4))
for (name, vals), c in zip(IJB.items(), [BLUE, ORANGE]):
    ax.plot(FAR, vals, "-o", color=c, lw=2, ms=7, markeredgecolor="white", label=name)
ax.set_xscale("log"); ax.set_xlabel("False accept rate (FAR)"); ax.set_ylabel("TAR, %")
ax.set_title("IJB-B and IJB-C verification (PETALface ArcFace, ours)", loc="left", fontsize=12)
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig("fig5_ijb.png", dpi=170); plt.close()


# ---- LoRA scale at test time (our PETALface model) ----
SCALES = [0, 0.5, 0.75, 1]
HQ_SCALE = {   # accuracy % on LFW, CFP-FP, CPLFW, AgeDB, CALFW, CFP-FF
    0:    [99.783, 96.671, 93.567, 97.600, 95.883, 99.871],
    0.5:  [99.700, 96.500, 93.600, 97.383, 95.900, 99.829],
    0.75: [99.667, 96.643, 93.600, 97.167, 95.767, 99.829],
    1:    HQ["PETALface th=0.5"],
}
TINY_SCALE = {  # TinyFace Rank-1/5/20 %. Scale 0 was not run on TinyFace: pretrained model used instead
    0:    [38.92, 46.11, 52.87],
    0.5:  [40.83, 47.99, 54.48],
    0.75: [40.72, 48.18, 54.96],
    1:    [40.32, 48.50, 55.55],
}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
hq_mean = [np.mean(HQ_SCALE[s]) for s in SCALES]
a1.plot(SCALES, hq_mean, "-o", color=BLUE, lw=2, ms=8, markeredgecolor="white")
for s_, v in zip(SCALES, hq_mean):
    a1.annotate(f"{v:.2f}", (s_, v), textcoords="offset points", xytext=(0, 9), ha="center", color=INK, fontsize=9)
a1.set_title("Clean HQ sets (mean of 6)", loc="left", fontsize=11)
a1.set_xlabel("LoRA scale at test time"); a1.set_ylabel("Accuracy, %"); a1.set_ylim(96.7, 97.45)
r1 = [TINY_SCALE[s][0] for s in SCALES]
se = 0.8   # approx. standard error of Rank-1 with 3728 probes
a2.errorbar(SCALES[1:], r1[1:], yerr=se, fmt="-o", color=ORANGE, lw=2, ms=8, markeredgecolor="white", capsize=4)
a2.plot(SCALES[:2], r1[:2], "--", color=ORANGE, lw=1.5)
a2.plot([0], [r1[0]], "o", mfc="white", mec=ORANGE, ms=8, mew=2)
for s_, v in zip(SCALES, r1):
    a2.annotate(f"{v:.1f}", (s_, v), textcoords="offset points", xytext=(0, 12), ha="center", color=INK, fontsize=9)
a2.set_title("TinyFace Rank-1 (open marker: pretrained model)", loc="left", fontsize=11)
a2.set_xlabel("LoRA scale at test time"); a2.set_ylabel("Rank-1, %"); a2.set_ylim(36, 43.5)
fig.tight_layout(); fig.savefig("fig6_lora_scale.png", dpi=170); plt.close()

print("Mean HQ accuracy:")
for k, v in HQ.items():
    print(f"  {k:22s} {np.mean(v):.2f}")
