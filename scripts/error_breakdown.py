"""Where does GradeNet-L lose its error? Split by look, by fault and by region.

Runs a checkpoint on train_grade.py's validation samples and reports:
  - PSNR per look (style), worst first
  - PSNR with each fault present vs absent (global: exposure, white balance,
    tint, contrast, flat profile, saturation; local: bright sky, dark
    ground, backlit subject, light fall-off, subject color cast)
  - each region's share of the squared error vs its share of the pixels
    (sky, people, skin, distance, the rest)

Global faults reach the dataset only as a rendered LUT, so the fault
parameters are recovered by replaying each validation sample's seeded RNG
through the same calls (checked against the sample's local fault tensor).

Usage:
  python scripts/error_breakdown.py --ckpt runs/grade_local_v8/best.pt --out runs/breakdown/v8.json
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from grademl.data import data_root
from grademl.grade import STYLES, random_fault, recipe_luts, style_onehot
from grademl.local import LocalGradeNet, apply_local
from grademl.local_looks import FinishBank, LocalGradePairs, make_local_batch, random_local_fault, region_masks
from grademl.metrics import psnr
from grademl.synthetic import list_images

REPO = Path(__file__).resolve().parents[1]

# (name, test on the replayed global ProLook)
GLOBAL_FAULTS = [
    ("exposure", lambda f: abs(f.ev) > 0.15),
    ("white balance", lambda f: abs(f.temp) > 0.05),
    ("tint", lambda f: abs(f.tint) > 0.03),
    ("contrast", lambda f: abs(f.contrast) > 0.1),
    ("saturation", lambda f: abs(np.log(f.saturation)) > 0.1),
]
LOCAL_FAULTS = ["bright sky", "dark ground", "backlit subject", "light fall-off", "subject cast"]


class Replayed(LocalGradePairs):
    """LocalGradePairs that also returns the sample's fault descriptors."""

    def __getitem__(self, i: int):
        photo, maps, fault, local, style = super().__getitem__(i)
        assert not self.train
        rng = random.Random(self.seed * 1_000_003 + i)  # same calls, same order as LocalGradePairs
        clean = rng.random() < self.p_clean
        flags = np.zeros(len(GLOBAL_FAULTS) + 1 + len(LOCAL_FAULTS), dtype=np.float32)
        if not clean:
            state = rng.getstate()
            flat = rng.random() < 0.25  # random_fault's first draw: flat camera profile
            rng.setstate(state)
            look = random_fault(rng)
            flags[: len(GLOBAL_FAULTS)] = [test(look) for _, test in GLOBAL_FAULTS]
            flags[len(GLOBAL_FAULTS)] = flat
            replay = random_local_fault(rng, self.p_local)
            assert torch.allclose(replay, local), "RNG replay diverged from the dataset"
            loc = len(GLOBAL_FAULTS) + 1
            flags[loc:] = [local[0] > 0, local[1] < 0, local[2] < 0, local[3] != 0, local[6:8].abs().sum() > 0]
        return photo, maps, fault, local, style, torch.tensor(clean), torch.from_numpy(flags)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=REPO / "runs/grade_local_v8/best.pt")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    device = torch.device("cuda")
    ck = torch.load(args.ckpt, map_location="cpu")
    cfg, dc = ck["cfg"], ck["cfg"]["data"]
    net = LocalGradeNet(cond_dim=len(STYLES), **cfg["model"]).to(device).eval()
    net.load_state_dict(ck["model"])
    photos = list_images(data_root() / dc["images"])
    val_set = Replayed(photos[:: dc["val_every_nth"]], data_root() / dc["maps"], train=False,
                       length=dc["val_samples"], p_clean=dc["p_clean"], p_none=dc["p_none"],
                       p_local=dc.get("p_local", 0.6))
    loader = DataLoader(val_set, batch_size=50, num_workers=6)
    recipes = recipe_luts(cfg["model"]["lut_size"], device)
    bank = FinishBank(STYLES, cfg["model"]["lut_size"], device)

    region_names = ["sky", "person", "skin", "far", "rest"]
    rec = {"psnr": [], "style": [], "clean": [], "flags": [], "err": [], "area": []}
    with torch.no_grad():
        for photo, maps, fault, local, style, clean, flags in loader:
            photo, maps, fault, local, style = [t.to(device) for t in (photo, maps, fault, local, style)]
            inp, tgt = make_local_batch(photo, maps, fault, local, style, recipes, bank)
            luts, grid = net(inp, style_onehot(style, device))
            out = apply_local(inp, luts, grid).clamp(0, 1)
            se = (out - tgt).pow(2).mean(1, keepdim=True)                       # (B, 1, H, W)
            m = region_masks(maps, photo)
            skin = m["skin"]
            person = (m["person"] - skin).clamp(0, 1)   # person without skin, so regions don't double count
            far = m["far"]
            rest = (1 - m["sky"] - m["person"] - far).clamp(0, 1)
            regions = torch.cat([m["sky"], person, skin, far, rest], 1)          # (B, 5, H, W)
            rec["err"] += (regions * se).sum((2, 3)).tolist()
            rec["area"] += regions.sum((2, 3)).tolist()
            rec["psnr"] += psnr(out, tgt).tolist()
            rec["style"] += style.tolist()
            rec["clean"] += clean.tolist()
            rec["flags"] += flags.tolist()

    p = np.array(rec["psnr"])
    styles = np.array(rec["style"])
    clean = np.array(rec["clean"], bool)
    flags = np.array(rec["flags"], bool)
    err, area = np.array(rec["err"]), np.array(rec["area"])
    out = {"ckpt": str(args.ckpt), "n": len(p), "psnr": float(p.mean()),
           "clean": float(p[clean].mean()), "faulty": float(p[~clean].mean())}
    print(f"{args.ckpt}  {len(p)} val samples   psnr {p.mean():.2f}   clean {p[clean].mean():.2f} "
          f"(n={clean.sum()})   faulty {p[~clean].mean():.2f}")

    print("\nby look (worst first)          psnr     n")
    by_style = {}
    for s in range(len(STYLES)):
        sel = styles == s
        by_style[STYLES[s]] = {"psnr": float(p[sel].mean()), "n": int(sel.sum()),
                               "clean": float(p[sel & clean].mean()) if (sel & clean).any() else None}
    for name, v in sorted(by_style.items(), key=lambda kv: kv[1]["psnr"]):
        print(f"  {name:28s} {v['psnr']:6.2f} {v['n']:5d}")
    out["by_style"] = by_style

    print("\nby fault (faulty samples)     with  without   gap     n")
    names = [n for n, _ in GLOBAL_FAULTS] + ["flat profile"] + LOCAL_FAULTS
    by_fault = {}
    for j, name in enumerate(names):
        on, off = ~clean & flags[:, j], ~clean & ~flags[:, j]
        by_fault[name] = {"with": float(p[on].mean()), "without": float(p[off].mean()), "n": int(on.sum())}
        v = by_fault[name]
        print(f"  {name:26s} {v['with']:6.2f}  {v['without']:6.2f}  {v['with'] - v['without']:+5.2f}  {v['n']:5d}")
    out["by_fault"] = by_fault

    # Least-squares attribution: per-sample MSE ~ intercept + sum of fault flags.
    x = np.concatenate([np.ones((len(p), 1)), flags], 1)[~clean]
    mse = 10 ** (-p[~clean] / 10)
    coef, *_ = np.linalg.lstsq(x, mse, rcond=None)
    print(f"\nMSE attribution (x1e4; base {coef[0] * 1e4:.1f} for a faulty sample with none of these):")
    attr = {name: float(c) for name, c in zip(names, coef[1:])}
    for name, c in sorted(attr.items(), key=lambda kv: -kv[1]):
        print(f"  {name:26s} {c * 1e4:+6.1f}")
    out["mse_attribution"] = {"base": float(coef[0]), **attr}

    print("\nby region          share of error   share of pixels   PSNR in region")
    by_region = {}
    for r, name in enumerate(region_names):
        share_e = err[:, r].sum() / err.sum()
        share_a = area[:, r].sum() / area.sum()
        rp = 10 * np.log10(1 / (err[:, r].sum() / area[:, r].sum()))
        by_region[name] = {"error_share": float(share_e), "pixel_share": float(share_a), "psnr": float(rp)}
        print(f"  {name:16s} {share_e:12.1%} {share_a:16.1%} {rp:14.2f}")
    out["by_region"] = by_region

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
