"""Explainers for the paper: the Schaefer parcellation, CorrCA, and the order in which the lightweight model adds regions.

    python -m experiments.explainers      # -> figures/ex_*.png, results/grid3/top10_regions.csv, results/grid3/explainers.json

Atlas images (MNI152 2 mm) are the ones the registration pipeline downloaded (tmp_fmri_registered/nilearn_data): Schaefer
2018 200 parcels / 7 networks, and Harvard-Oxford cortical max-probability (thr 25%) for anatomical names. NIfTI files are
read with a small numpy reader (no nibabel in this environment).
Top-k ordering: experiments.grid3.TopK's criterion on all 9 games with the every-play Gaussian target: for each region,
the largest |weighted correlation| between the region's signal at tau + l (l = 0..6) and the training label y(tau)
(class-balanced sample weights); regions ranked by it. Per-fold ranks repeat that on each fold's 8 training games.
"""
import gzip
import json
import re
import struct

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import eigh

from . import aligned_run as AR
from . import data as D
from . import tgt_common as TC
from . import windowed as W
from .rep_core import GM_DIR, atlas, window
from .rep_reps import _cat, corrca

NL = D.REPO / "tmp_fmri_registered" / "nilearn_data"
FIG = D.REPO / "figures"
OUT = D.REPO / "results" / "grid3"
NETL = {"Vis": "Visual", "SomMot": "Somatomotor", "DorsAttn": "Dorsal attention", "SalVentAttn": "Salience / ventral attention",
        "Limbic": "Limbic", "Cont": "Control", "Default": "Default mode"}


def read_nii(path):
    raw = gzip.open(path, "rb").read()
    h = raw[:348]
    dims = struct.unpack("<8h", h[40:56])
    dt = struct.unpack("<h", h[70:72])[0]
    off = int(struct.unpack("<f", h[108:112])[0])
    srow = np.array(struct.unpack("<12f", h[280:328])).reshape(3, 4)
    dtype = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64, 512: np.uint16, 768: np.uint32}[dt]
    shape = dims[1:1 + dims[0]][:3]
    arr = np.frombuffer(raw[off:], dtype=dtype, count=int(np.prod(shape))).reshape(shape, order="F")
    return arr, srow


def to_mni(ijk, srow):
    return ijk @ srow[:, :3].T + srow[:, 3]


def schaefer_table():
    img, srow = read_nii(NL / "schaefer_2018" / "Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz")
    lab = pd.read_csv(NL / "schaefer_2018" / "Schaefer2018_200Parcels_7Networks_order.txt", sep="\t", header=None, names=["i", "name", "r", "g", "b", "a"])
    ho, srow2 = read_nii(NL / "fsl" / "data" / "atlases" / "HarvardOxford" / "HarvardOxford-cort-maxprob-thr25-2mm.nii.gz")
    xml = (NL / "fsl" / "data" / "atlases" / "HarvardOxford-Cortical.xml").read_text()
    honames = {int(i) + 1: n for i, n in re.findall(r'<label index="(\d+)"[^>]*>([^<]+)</label>', xml)}
    rows = []
    for _, r in lab.iterrows():
        ijk = np.argwhere(img == r.i)
        xyz = to_mni(ijk.astype(float), srow).mean(0)
        hv = ho[tuple(ijk.T)] if ho.shape == img.shape else np.zeros(len(ijk), int)
        hv = hv[hv > 0]
        an = honames.get(int(np.bincount(hv).argmax()), "?") if len(hv) else "outside Harvard-Oxford cortex"
        short = r["name"].replace("7Networks_", "")
        parts = short.split("_")
        rows.append(dict(name=short, hemi="right" if parts[0] == "RH" else "left", network=parts[1], x=xyz[0], y=xyz[1], z=xyz[2],
                         n_vox=len(ijk), anatomy=an, color=f"#{r.r:02x}{r.g:02x}{r.b:02x}"))
    return pd.DataFrame(rows)


def assoc(games, tg, at="schaefer215", pa=0, pr=6):
    """(R, 7) |weighted correlation| of region at tau + l with y(tau) (TopK criterion)."""
    X = atlas(at)
    y = np.concatenate([np.tile(tg[g][0], X[g].shape[0]) for g in games]).astype(float)
    w = W.balance(y, np.concatenate([np.tile(tg[g][1], X[g].shape[0]) for g in games]))
    out = []
    for l in range(-pa, pr + 1):
        Z = np.concatenate([window(X[g], -l, l)[..., -X[g].shape[2]:].reshape(-1, X[g].shape[2]) for g in games])
        mz, my = np.average(Z, 0, w), np.average(y, weights=w)
        cov = np.average((Z - mz) * (y - my)[:, None], 0, w)
        out.append(np.abs(cov / np.sqrt(np.average((Z - mz) ** 2, 0, w) * np.average((y - my) ** 2, weights=w) + 1e-12)))
    return np.stack(out, 1)


def isc(X):
    """leave-one-out inter-subject correlation per region: X (N, T, R) -> (R,)"""
    N_ = X.shape[0]
    rs = []
    for i in range(N_):
        a, b = X[i], np.delete(X, i, 0).mean(0)
        a = (a - a.mean(0)) / (a.std(0) + 1e-9); b = (b - b.mean(0)) / (b.std(0) + 1e-9)
        rs.append((a * b).mean(0))
    return np.mean(rs, 0)


def glass(ax, xyz, c, s, views=(0, 1), title=None):
    o = np.argsort(xyz[:, 2] if views == (0, 1) else xyz[:, 0])
    ax.scatter(xyz[o, views[0]], xyz[o, views[1]], c=np.asarray(c, dtype=object)[o] if not np.isscalar(c) else c, s=s, linewidths=0.3, edgecolors="white")
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9)


def main():
    res = {}
    names = [str(n) for n in np.load(D.REPO / "data/fmri_registered/schaefer215/names.npy", allow_pickle=True)]
    S = schaefer_table()
    cort = S.set_index("name")
    # ---------------- Schaefer figure 1: the 200 parcels and 7 networks
    fig = plt.figure(figsize=(15, 6.2), facecolor="white")
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1.25, 1, 0.9], wspace=0.05, left=0.02, right=0.99, top=0.82, bottom=0.05)
    xyz = S[["x", "y", "z"]].to_numpy()
    for k, (v, t) in enumerate((((0, 1), "from above (x, y)"), ((1, 2), "from the side (y, z)"), ((0, 2), "from behind (x, z)"))):
        glass(fig.add_subplot(gs[k]), xyz, S.color.to_numpy(), 60, v, t)
    ax = fig.add_subplot(gs[3]); ax.axis("off")
    cnt = S.groupby("network").size()
    for i, (k, lab) in enumerate(NETL.items()):
        ax.scatter([0.05], [0.9 - i * 0.12], s=120, color=S[S.network == k].color.iloc[0]); ax.text(0.12, 0.9 - i * 0.12, f"{lab} ({cnt[k]} parcels)", va="center", fontsize=10)
    ax.text(0.0, 0.02, "+ 15 subcortical regions (not drawn)\nin our 215-region version", fontsize=9, color="#666")
    ax.set_xlim(0, 1); ax.set_ylim(-0.05, 1)
    fig.suptitle("The Schaefer parcellation: 200 cortical parcels (dots at each parcel's centre, MNI space), each assigned to one of 7 networks", x=0.02, ha="left", fontsize=12)
    fig.text(0.02, 0.88, "Parcels come from resting-state functional connectivity (Schaefer et al. 2018); networks from Yeo et al. 2011. "
             "Each parcel's signal = the mean BOLD of its voxels, one number per second.", fontsize=9, color="#555")
    fig.savefig(FIG / "ex_schaefer_parcels.png", dpi=140); plt.close(fig)

    # ---------------- Schaefer figure 2: one region's signal across viewers + how shared each network is
    X = atlas("schaefer215")
    iscs = np.mean([isc(X[g]) for g in D.GAMES], 0)
    net = np.array(["Subcortical" if n.startswith("sub_") else n.split("_")[1] for n in names])
    j = names.index("RH_Vis_12")
    fig = plt.figure(figsize=(15, 5.4), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1], wspace=0.25, left=0.05, right=0.98, top=0.82, bottom=0.12)
    ax = fig.add_subplot(gs[0]); g = 2
    for i in range(14):
        ax.plot(X[g][i, :, j], color="#bbb", lw=0.6)
    ax.plot(X[g][:, :, j].mean(0), color="#257de0", lw=2, label="mean of the 14 viewers")
    for e in TC.event_times("all")[g]:
        ax.axvline(e, color="#999", lw=0.6, ls=":")
    for e in TC.event_times("main")[g]:
        ax.axvline(e, color="#ec4647", lw=1.2)
    ax.set_xlabel("second of game 2 (dotted: every play; red: big swings)"); ax.set_ylabel("BOLD (z)")
    ax.set_title(f"One parcel, right visual 12 ({cort.loc['RH_Vis_12','anatomy']}): each viewer (grey) and their mean; inter-viewer correlation {iscs[j]:.2f}", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax = fig.add_subplot(gs[1])
    order = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default", "Subcortical"]
    vals = [iscs[net == k].mean() for k in order]
    cols = [S[S.network == k].color.iloc[0] if k in NETL else "#999" for k in order]
    ax.barh(range(len(order))[::-1], vals, color=cols)
    ax.set_yticks(range(len(order))[::-1], [NETL.get(k, "Subcortical") for k in order], fontsize=9)
    ax.set_xlabel("mean inter-viewer correlation of its parcels"); ax.set_title("How much of each network is shared across viewers", loc="left", fontsize=10)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.suptitle("What a Schaefer region's signal looks like: the video drives visual cortex the same way in every viewer", x=0.02, ha="left", fontsize=12)
    fig.savefig(FIG / "ex_schaefer_signal.png", dpi=140); plt.close(fig)
    res["isc_by_network"] = {k: round(float(v), 3) for k, v in zip(order, vals)}

    # ---------------- top-10 ordering (every-play Gaussian target, all 9 games) + per-fold ranks
    tg = AR.aligned_targets("all", "gauss")
    Aall = assoc(D.GAMES, tg)
    score, lag = Aall.max(1), Aall.argmax(1)
    rank = np.argsort(score)[::-1]
    fold_ranks = []
    for t in D.GAMES:
        r_ = np.argsort(assoc([g for g in D.GAMES if g != t], tg).max(1))[::-1]
        fold_ranks.append({int(p): i + 1 for i, p in enumerate(r_)})
    rows = []
    for i, p in enumerate(rank[:10]):
        n = names[p]
        c = cort.loc[n] if n in cort.index else None
        fr = [fk[int(p)] for fk in fold_ranks]
        rows.append(dict(rank=i + 1, region=n, hemisphere=("right" if n.startswith("RH") else "left") if c is not None else "",
                         network=NETL.get(n.split("_")[1], n.split("_")[1]) if c is not None else "subcortical",
                         anatomy=c.anatomy if c is not None else "", mni=f"({c.x:.0f}, {c.y:.0f}, {c.z:.0f})" if c is not None else "",
                         association=round(float(score[p]), 3), peak_second=f"τ+{int(lag[p])}", isc=round(float(iscs[p]), 2),
                         folds_in_top10=int(sum(x <= 10 for x in fr)), fold_rank_range=f"{min(fr)}–{max(fr)}",
                         folds_same_rank=int(sum(x == i + 1 for x in fr))))
    T10 = pd.DataFrame(rows)
    T10.to_csv(OUT / "top10_regions.csv", index=False)
    print(T10.to_string())
    # figure: where the 10 are + their association and timing
    fig = plt.figure(figsize=(15, 6), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.25, 1.3], wspace=0.12, left=0.02, right=0.98, top=0.83, bottom=0.1)
    for k, (v, t) in enumerate((((0, 1), "from above (x, y)"), ((1, 2), "from the side (y, z)"))):
        ax = fig.add_subplot(gs[k])
        glass(ax, xyz, "#e6e6e6", 30, v, t)
        for _, r in T10.iterrows():
            c = cort.loc[r.region]
            p_ = np.array([c.x, c.y, c.z])
            ax.scatter([p_[v[0]]], [p_[v[1]]], s=260, color=c.color, edgecolors="#191919", linewidths=1, zorder=3)
            ax.text(p_[v[0]], p_[v[1]], str(r["rank"]), ha="center", va="center", fontsize=8, color="white", zorder=4, fontweight="bold")
    ax = fig.add_subplot(gs[2])
    H_ = np.array([Aall[names.index(r.region)] for _, r in T10.iterrows()])
    ax.imshow(H_, aspect="auto", cmap="Purples", vmin=0, vmax=H_.max())
    for i in range(H_.shape[0]):
        for j_ in range(7):
            ax.text(j_, i, f"{H_[i, j_]:.2f}", ha="center", va="center", fontsize=7, color="white" if H_[i, j_] > 0.6 * H_.max() else "#191919")
    ax.set_yticks(range(len(T10)), [f"{r['rank']}. {r.region}" for _, r in T10.iterrows()], fontsize=8)
    ax.set_xticks(range(7), [f"τ+{l}" if l else "τ" for l in range(7)])
    ax.set_title("|correlation with the every-play target| by second after τ", loc="left", fontsize=10)
    fig.suptitle("The lightweight model's regions, in the order they are added (k = 1 … 10): numbered dots, coloured by network",
                 x=0.02, ha="left", fontsize=12)
    fig.savefig(FIG / "ex_top10_regions.png", dpi=140); plt.close(fig)

    # ---------------- CorrCA figure 1: toy example, PCA vs CorrCA
    rng = np.random.default_rng(1)
    Tn, Nv = 400, 6
    t = np.arange(Tn)
    s = np.convolve(rng.standard_normal(Tn + 40), np.ones(20) / np.sqrt(20), "same")[20:20 + Tn]
    a = np.array([1.0, 0.45]); a /= np.linalg.norm(a)
    u = np.array([-0.35, 1.0]); u /= np.linalg.norm(u)
    Xs = []
    for i in range(Nv):
        noise = np.convolve(rng.standard_normal(Tn + 40), np.ones(15) / np.sqrt(15), "same")[20:20 + Tn]
        Xs.append(np.outer(s, a) * 1.0 + np.outer(noise, u) * 2.6 + rng.standard_normal((Tn, 2)) * 0.35)
    Xs = np.stack(Xs)
    Xc = Xs - Xs.mean(1, keepdims=True)
    Rw = np.einsum("itr,its->rs", Xc, Xc); Sg = Xc.sum(0); Rb = (Sg.T @ Sg - Rw) / (Nv - 1)
    rho, V = eigh(Rb, Rw); v_cc = V[:, np.argmax(rho)]; v_cc /= np.linalg.norm(v_cc)
    ev, EV = np.linalg.eigh(Xc.reshape(-1, 2).T @ Xc.reshape(-1, 2)); v_pc = EV[:, -1]
    def proj_isc(v):
        P = Xc @ v
        return P, np.mean([np.corrcoef(P[i], np.delete(P, i, 0).mean(0))[0, 1] for i in range(Nv)])
    Pp, ip = proj_isc(v_pc); Pc, ic = proj_isc(v_cc)
    fig = plt.figure(figsize=(15, 5.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.6], hspace=0.5, wspace=0.15, left=0.04, right=0.98, top=0.82, bottom=0.1)
    ax = fig.add_subplot(gs[:, 0])
    cols = plt.cm.tab10(np.arange(Nv))
    for i in range(Nv):
        ax.scatter(Xc[i, :, 0], Xc[i, :, 1], s=4, color=cols[i], alpha=0.35)
    for vv, col, lab in ((v_pc, "#555555", "PCA direction: most variance"), (v_cc, "#257de0", "CorrCA weights: most agreement across viewers")):
        sg = 1 if vv[1] >= 0 else -1
        ax.plot([-sg * vv[0] * 7, sg * vv[0] * 7], [-sg * vv[1] * 7, sg * vv[1] * 7], color=col, lw=3, zorder=5, label=lab)
    ax.set_xlim(-8, 8); ax.set_ylim(-8, 8)
    ax.legend(frameon=True, fontsize=8, loc="lower left")
    ax.set_xlabel("voxel 1"); ax.set_ylabel("voxel 2"); ax.set_aspect("equal")
    ax.set_title("Toy data: 6 viewers (colours), 2 voxels", loc="left", fontsize=10)
    for k, (P, i_, lab, col) in enumerate(((Pp, ip, "projected on the PCA direction", "#9c9c9c"), (Pc, ic, "projected on the CorrCA direction", "#257de0"))):
        ax = fig.add_subplot(gs[k, 1])
        for i in range(Nv):
            ax.plot(t, P[i] / P[i].std(), color=cols[i], lw=0.8, alpha=0.8)
        ax.set_title(f"Each viewer's signal {lab}: inter-viewer correlation {i_:.2f}", loc="left", fontsize=10, color=col if k else "#555")
        ax.set_yticks([])
        for s_ in ("top", "right", "left"):
            ax.spines[s_].set_visible(False)
    fig.suptitle("CorrCA in one picture: each viewer = a shared, stimulus-driven signal plus larger private 'noise'. PCA follows the largest variance "
                 "(the noise);\nCorrCA finds the weights whose output agrees across viewers (the shared signal).", x=0.02, ha="left", fontsize=11)
    fig.savefig(FIG / "ex_corrca_toy.png", dpi=140); plt.close(fig)
    res["toy"] = dict(isc_pca=round(float(ip), 3), isc_corrca=round(float(ic), 3))

    # ---------------- CorrCA figure 2: real data: spectrum, one component vs one raw cube
    G12 = atlas("gm12")
    Vr, rhor, Ar = corrca(_cat(G12, D.GAMES), 0.05)
    g = 2
    Y = G12[g] @ Vr[:, :1]
    i_cubes = isc(G12[g])
    med = int(np.argsort(i_cubes)[len(i_cubes) // 2])
    fig = plt.figure(figsize=(15, 6), facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 2.2], hspace=0.55, wspace=0.18, left=0.06, right=0.98, top=0.84, bottom=0.1)
    ax = fig.add_subplot(gs[:, 0])
    ax.bar(range(1, 21), rhor[:20], color=["#257de0" if k < 5 else "#bbb" for k in range(20)])
    ax.set_xlabel("component (sorted by agreement)"); ax.set_ylabel("training inter-viewer correlation ρ"); ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_title("How much viewers agree on each component\n(blue = the 5 Model B uses)", loc="left", fontsize=10)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    for k, (Z, lab, col) in enumerate(((G12[g][:, :, med], f"one raw 12-mm cube (median agreement, inter-viewer r = {i_cubes[med]:.2f})", "#9c9c9c"),
                                       (Y[:, :, 0], f"component 1 = weighted sum of all 938 cubes (inter-viewer r = {isc(Y)[0]:.2f})", "#257de0"))):
        ax = fig.add_subplot(gs[k, 1])
        for i in range(14):
            z = (Z[i] - Z[i].mean()) / (Z[i].std() + 1e-9)
            ax.plot(z, color=col, lw=0.6, alpha=0.45)
        ax.plot(((Z - Z.mean(1, keepdims=True)) / (Z.std(1, keepdims=True) + 1e-9)).mean(0), color="#191919", lw=1.4)
        for e in TC.event_times("main")[g]:
            ax.axvline(e, color="#ec4647", lw=1)
        ax.set_title(f"Game 2, all 14 viewers: {lab}", loc="left", fontsize=10); ax.set_yticks([])
        for s_ in ("top", "right", "left"):
            ax.spines[s_].set_visible(False)
    ax.set_xlabel("second of game 2 (red: big swings; black: mean of viewers)")
    fig.suptitle("CorrCA on the real data: one component pools many weak, noisy cubes into a signal the viewers share", x=0.02, ha="left", fontsize=12)
    fig.savefig(FIG / "ex_corrca_real.png", dpi=140); plt.close(fig)
    res["rho"] = [round(float(r), 3) for r in rhor[:20]]
    res["cube_median_isc_game2"] = round(float(i_cubes[med]), 3)
    res["component1_isc_game2"] = round(float(isc(Y)[0]), 3)
    (OUT / "explainers.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
