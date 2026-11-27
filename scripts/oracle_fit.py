"""Ceiling test: how far could GradeNet-L's output format go on each photo?

Skips the network and fits the output directly to each validation target by
gradient descent, at increasing freedom. The gaps say where the error is:

  model     the trained network's prediction (reference)
  bank      per-photo LUT weights (K x n_luts) + grid, the learned basis
            frozen: everything the network could output
  free      K free 33^3 LUTs + grid: the best this format (K LUTs blended by
            a 16x16 x 8-luma bilateral grid) can do at all
  free_big  free LUTs + a 32x32 x 16-luma grid: is the grid too coarse?
  global    one free LUT, no grid: what a single color mapping can do

model -> bank is what a better network could gain with the same basis;
bank -> free what a richer basis could add; free -> free_big what a finer
grid could add. Free LUTs are fit to the same pixels they are scored on, so
those rows are upper bounds, not achievable scores.

Usage:
  python scripts/oracle_fit.py --ckpt runs/grade_local_v5/best.pt --n 200
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from grademl.data import data_root
from grademl.grade import STYLES, recipe_luts, style_onehot
from grademl.local import LocalGradeNet, apply_local, halo
from grademl.local_looks import FinishBank, LocalGradePairs, make_local_batch
from grademl.lut import apply_lut, lut_smoothness
from grademl.metrics import delta_e76, psnr
from grademl.synthetic import list_images

REPO = Path(__file__).resolve().parents[1]


def fit(params: list[torch.Tensor], render, tgt, steps: int, lrs: list[float], reg=None) -> torch.Tensor:
    """Adam on `params` to minimise MSE(render(), tgt) (+ reg()); returns the final render."""
    opt = torch.optim.Adam([{"params": [p], "lr": lr} for p, lr in zip(params, lrs)])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        out = render()
        loss = F.mse_loss(out, tgt) + (reg() if reg else 0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        return render().clamp(0, 1)


def resize_grid(grid: torch.Tensor, bins: int, size: int) -> torch.Tensor:
    """(B, K, G, h, w) -> (B, K, bins, size, size), trilinear."""
    return F.interpolate(grid, size=(bins, size, size), mode="trilinear", align_corners=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=REPO / "runs/grade_local_v5/best.pt")
    ap.add_argument("--n", type=int, default=200, help="validation samples (the first n of train_grade's val set)")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--out", type=Path, help="write the summary JSON here")
    args = ap.parse_args()

    device = torch.device("cuda")
    ck = torch.load(args.ckpt, map_location="cpu")
    cfg = ck["cfg"]
    dc = cfg["data"]
    net = LocalGradeNet(cond_dim=len(STYLES), **cfg["model"]).to(device).eval()
    net.load_state_dict(ck["model"])
    for p in net.parameters():
        p.requires_grad_(False)

    # Same validation samples as train_grade.py (main source, every val_every_nth photo).
    photos = list_images(data_root() / dc["images"])
    val_photos = photos[:: dc["val_every_nth"]]
    val_set = LocalGradePairs(val_photos, data_root() / dc["maps"], train=False, length=dc["val_samples"],
                              p_clean=dc["p_clean"], p_none=dc["p_none"], p_local=dc.get("p_local", 0.6))
    val_set = torch.utils.data.Subset(val_set, range(args.n))
    loader = DataLoader(val_set, batch_size=args.batch, num_workers=4)
    recipes = recipe_luts(cfg["model"]["lut_size"], device)
    bank = FinishBank(STYLES, cfg["model"]["lut_size"], device)

    rows = {k: {"psnr": [], "delta_e": [], "halo": []} for k in ["model", "bank", "free", "free_big", "global"]}
    styled_mask, clean_mask = [], []
    for bi, batch in enumerate(loader):
        photo, maps, fault, local, style = [t.to(device) for t in batch]
        inp, tgt = make_local_batch(photo, maps, fault, local, style, recipes, bank)
        styled_mask += (style > 0).tolist()
        clean_mask += ((inp - photo).abs().flatten(1).amax(1) <= 1e-4).tolist()
        with torch.no_grad():
            h_cond = style_onehot(style, device)
            luts0, grid0 = net(inp, h_cond)
        k = luts0.shape[1]

        # bank: per-photo basis weights, initialised from what the network predicted
        with torch.no_grad():
            b = inp.shape[0]
            g = [net.encode(inp)[1], net.stats(inp), net.cond(h_cond)]
            w0 = net.lut_head(net.mlp(torch.cat(g, 1))).reshape(b, k, -1)
        w = w0.clone().requires_grad_(True)
        gb = grid0.clone().requires_grad_(True)

        def render_bank():
            luts = net.luts(w.reshape(-1, w.shape[-1])).reshape(b, k, *luts0.shape[2:])
            return apply_local(inp, luts, gb)

        out_bank = fit([w, gb], render_bank, tgt, args.steps, [2e-2, 5e-2])

        # free: K free LUTs + the same grid size, from the network's prediction
        lf = luts0.clone().requires_grad_(True)
        gf = grid0.clone().requires_grad_(True)
        out_free = fit([lf, gf], lambda: apply_local(inp, lf, gf), tgt, args.steps, [5e-3, 5e-2],
                       reg=lambda: 1e-4 * lut_smoothness(lf))

        # free_big: free LUTs + a 2x finer grid in x, y and luma
        lfb = luts0.clone().requires_grad_(True)
        gfb = resize_grid(grid0, 2 * grid0.shape[2], 2 * grid0.shape[-1]).contiguous().requires_grad_(True)
        out_big = fit([lfb, gfb], lambda: apply_local(inp, lfb, gfb), tgt, args.steps, [5e-3, 5e-2],
                      reg=lambda: 1e-4 * lut_smoothness(lfb))

        # global: one free LUT, initialised from the network's mean LUT
        lg = luts0.mean(1).clone().requires_grad_(True)
        out_global = fit([lg], lambda: apply_lut(inp, lg), tgt, args.steps, [5e-3],
                         reg=lambda: 1e-4 * lut_smoothness(lg))

        with torch.no_grad():
            out_model = apply_local(inp, luts0, grid0).clamp(0, 1)
            for name, out in [("model", out_model), ("bank", out_bank), ("free", out_free),
                              ("free_big", out_big), ("global", out_global)]:
                rows[name]["psnr"] += psnr(out, tgt).tolist()
                rows[name]["delta_e"] += delta_e76(out, tgt).tolist()
                rows[name]["halo"] += (halo(inp, out, tgt) * 100).tolist()
        print(f"batch {bi + 1}/{len(loader)}  " + "  ".join(
            f"{n} {np.mean(r['psnr']):.2f}" for n, r in rows.items()), flush=True)

    styled, clean = np.array(styled_mask), np.array(clean_mask)
    summary = {}
    print(f"\n{'':10s} {'psnr':>7s} {'styled':>7s} {'none':>7s} {'clean':>7s} {'faulty':>7s} {'dE':>6s} {'halo':>6s}"
          f"   ({args.n} val samples, {clean.sum()} clean)")
    for name, r in rows.items():
        p = np.array(r["psnr"])
        summary[name] = {"psnr": float(p.mean()), "psnr_styled": float(p[styled].mean()),
                         "psnr_none": float(p[~styled].mean()), "psnr_clean": float(p[clean].mean()),
                         "psnr_faulty": float(p[~clean].mean()), "delta_e": float(np.mean(r["delta_e"])),
                         "halo": float(np.mean(r["halo"]))}
        s = summary[name]
        print(f"{name:10s} {s['psnr']:7.2f} {s['psnr_styled']:7.2f} {s['psnr_none']:7.2f} "
              f"{s['psnr_clean']:7.2f} {s['psnr_faulty']:7.2f} {s['delta_e']:6.2f} {s['halo']:6.3f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"ckpt": str(args.ckpt), "n": args.n, "steps": args.steps,
                                        "rows": summary}, indent=2))


if __name__ == "__main__":
    main()
