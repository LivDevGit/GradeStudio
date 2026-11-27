"""Train GradeNet: per-photo correction + grading in a colorist direction.

Each sample: a finished Unsplash photo, a random technical fault and a
style; the input is the faulty photo, the target the finished photo in that
style (grademl.grade.make_grade_batch). Validation also reports what the
fixed preset gives on the faulty photo ("preset"): the gap is what the
per-photo model adds.

Usage:
  python scripts/train_grade.py --config configs/grade_v1.yaml
  python scripts/train_grade.py --config ... --epochs 1 --name smoke --limit 2000
"""
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

from grademl.data import data_root
from grademl.grade import STYLES, GradePairs, make_grade_batch, recipe_luts, style_onehot
from grademl.local import LocalGradeNet, apply_local, grid_tv, halo, random_shifts
from grademl.local_looks import FinishBank, LocalGradePairs, loss_weights, make_local_batch, scene_targets
from grademl.lut import apply_lut, lut_monotonicity, lut_smoothness
from grademl.metrics import delta_e76, psnr
from grademl.model import GradeNet
from grademl.synthetic import list_images
from grademl.utils import seed_everything, worker_init

REPO = Path(__file__).resolve().parents[1]


def build(batch, device, recipes, bank, weights: dict | None = None, scene: bool = False):
    """Move a loader batch to the GPU -> (clean photo, input, target, style, loss weights or None,
    scene-head targets or None)."""
    batch = [t.to(device, non_blocking=True) for t in batch]
    if bank is None:
        photo, fault, style = batch
        return (photo, *make_grade_batch(photo, fault, style, recipes), style, None, None)
    photo, maps, fault, local, style = batch
    w = loss_weights(maps, photo, **weights) if weights else None
    sc = scene_targets(maps, photo, 16) if scene else None
    return (photo, *make_local_batch(photo, maps, fault, local, style, recipes, bank), style, w, sc)


def predict(model, inp, style, device):
    """Graded input + (LUTs, grid or None) for the regularizers + scene logits (or None)."""
    if isinstance(model, LocalGradeNet):
        if model.scene is not None:
            luts, grid, scene = model(inp, style_onehot(style, device), return_scene=True)
        else:
            (luts, grid), scene = model(inp, style_onehot(style, device)), None
        return apply_local(inp, luts, grid), luts, grid, scene
    lut = model(inp, style_onehot(style, device))
    return apply_lut(inp, lut), lut, None, None


@torch.no_grad()
def evaluate(model, loader, device, recipes, bank=None, n_samples: int = 8):
    model.eval()
    scores = {k: [] for k in ["psnr", "delta_e", "psnr_none", "psnr_styled", "preset_styled", "no_op", "halo",
                              "scene_err"]}
    samples = []
    has_scene = getattr(model, "scene", None) is not None
    for batch in loader:
        photo, inp, tgt, style, _, sc = build(batch, device, recipes, bank, scene=has_scene)
        out, _, _, scene = predict(model, inp, style, device)
        if scene is not None:  # mean |predicted - true| scene-map coverage, x100
            scores["scene_err"] += ((scene.sigmoid() - sc).abs().mean((1, 2, 3)) * 100).tolist()
        p = psnr(out, tgt)
        # Faulty inputs only: on a fault-free photo the fixed preset is the
        # target itself (infinite PSNR), which would swamp the comparison.
        faulty = (inp - photo).abs().flatten(1).amax(1) > 1e-4
        styled = (style > 0) & faulty
        scores["psnr"] += p.tolist()
        scores["delta_e"] += delta_e76(out, tgt).tolist()
        if isinstance(model, LocalGradeNet):  # x100: % of the 0..1 range
            scores["halo"] += (halo(inp, out.clamp(0, 1), tgt) * 100).tolist()
        scores["psnr_none"] += p[(style == 0) & faulty].tolist()
        scores["psnr_styled"] += p[styled].tolist()
        # A fixed filter: the recipe applied to the faulty photo as it is.
        scores["preset_styled"] += psnr(apply_lut(inp[styled], recipes[style[styled]]), tgt[styled]).tolist()
        scores["no_op"] += psnr(inp[faulty], tgt[faulty]).tolist()
        for i in range(min(n_samples - len(samples) // 3, len(inp))):
            samples += [inp[i], out[i].clamp(0, 1), tgt[i]]
    model.train()
    return {k: float(np.mean(v)) for k, v in scores.items() if v}, make_grid(samples, nrow=3, padding=4)


@torch.no_grad()
def update_ema(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    """ema <- decay * ema + (1 - decay) * model, parameters and buffers."""
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.lerp_(pm, 1 - decay)
    for be, bm in zip(ema.buffers(), model.buffers()):
        be.copy_(bm)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO / "configs/grade_v1.yaml")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--name")
    ap.add_argument("--limit", type=int, help="use only N train photos (smoke tests)")
    ap.add_argument("--init", type=Path, help="start from these weights (fine-tune; fresh LR schedule)")
    ap.add_argument("--resume", type=Path, help="continue from a checkpoint (weights; the LR schedule is "
                    "fast-forwarded to its epoch, optimizer moments start fresh)")
    ap.add_argument("--eval-only", action="store_true", help="evaluate the --init weights and exit")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    if args.name:
        cfg["name"] = args.name
    tc, dc = cfg["train"], cfg["data"]

    seed_everything(cfg["seed"])
    device = torch.device("cuda")
    run_dir = REPO / "runs" / cfg["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    writer = SummaryWriter(run_dir)

    photos = list_images(data_root() / dc["images"])
    val_photos = photos[:: dc["val_every_nth"]]
    held_out = set(val_photos)
    train_photos = [p for p in photos if p not in held_out][: args.limit]
    # Extra photo sources for training (e.g. Open Images people). Validation
    # stays on the main source so runs remain comparable; each extra source
    # holds out every val_every_nth photo too (scripts/eval_local.py --source).
    maps_dirs = {data_root() / dc["images"]: data_root() / dc.get("maps", "")}
    for ex in dc.get("extra", []):
        extra = list_images(data_root() / ex["images"])
        if ex.get("keep"):
            import json
            keep = set(json.loads((data_root() / ex["keep"]).read_text())["keep"])
            extra = [p for p in extra if p.name in keep]
        extra_val = set(extra[:: ex.get("val_every_nth", 50)])
        extra_train = [p for p in extra if p not in extra_val]
        train_photos += extra_train
        maps_dirs[data_root() / ex["images"]] = data_root() / ex["maps"]
        print(f"extra source {ex['images']}: {len(extra_train)} train photos", flush=True)
    common = dict(p_clean=dc["p_clean"], p_none=dc["p_none"])
    arch = cfg.get("arch", "global")
    if arch == "local":
        maps = maps_dirs if len(maps_dirs) > 1 else data_root() / dc["maps"]
        common["p_local"] = dc.get("p_local", 0.6)
        train_set = LocalGradePairs(train_photos, maps, train=True, p_person_crop=dc.get("p_person_crop", 0.0),
                                    **common)
        val_set = LocalGradePairs(val_photos, maps, train=False, length=dc["val_samples"], **common)
    else:
        train_set = GradePairs(train_photos, train=True, **common)
        val_set = GradePairs(val_photos, train=False, length=dc["val_samples"], **common)
    sampler = None
    extra_weights = {data_root() / ex["images"]: ex.get("weight", 1.0) for ex in dc.get("extra", [])}
    if dc.get("person_boost", 1.0) != 1.0 or any(v != 1.0 for v in extra_weights.values()):
        w = train_set.sample_weights(dc.get("person_boost", 1.0))
        if extra_weights:  # extra sources: their own weight instead of the person boost
            w = torch.tensor([extra_weights.get(p.parent, float(wi)) for p, wi in zip(train_set.images, w)])
        sampler = torch.utils.data.WeightedRandomSampler(w, num_samples=len(train_set), replacement=True)
        has = torch.tensor([c > 0.03 for c in train_set.coverage])
        share = float(w[has].sum() / w.sum())
        print(f"sampling: {share:.0%} of samples have a person (person boost x{dc.get('person_boost', 1.0)}, "
              f"extra source weights {[ex.get('weight', 1.0) for ex in dc.get('extra', [])]})", flush=True)
    train_loader = DataLoader(train_set, batch_size=dc["batch_size"], shuffle=sampler is None, sampler=sampler,
                              drop_last=True,
                              num_workers=dc["workers"], pin_memory=True, persistent_workers=True,
                              worker_init_fn=worker_init, prefetch_factor=4)
    val_loader = DataLoader(val_set, batch_size=50, num_workers=8)

    if arch == "local":
        # Pretrained backbone weights are only read here; the checkpoint holds them afterwards.
        bw = tc.get("backbone_weights")
        model = LocalGradeNet(cond_dim=len(STYLES), **cfg["model"],
                              backbone_weights=str(Path(bw).expanduser()) if bw else None).to(device)
        bank = FinishBank(STYLES, cfg["model"]["lut_size"], device)
    else:
        model = GradeNet(len(STYLES), **cfg["model"]).to(device)
        bank = None
    recipes = recipe_luts(cfg["model"]["lut_size"], device)
    # A pretrained backbone trains at backbone_lr x the rate of the new layers.
    pre = list(model.features.parameters()) if getattr(model, "backbone", "conv") != "conv" else []
    pre_ids = {id(p) for p in pre}
    rest = [p for p in model.parameters() if id(p) not in pre_ids]
    lrs = [tc["lr"]] + ([tc["lr"] * tc.get("backbone_lr", 1.0)] if pre else [])
    groups = [{"params": rest, "lr": lrs[0]}] + ([{"params": pre, "lr": lrs[1]}] if pre else [])
    opt = torch.optim.AdamW(groups, weight_decay=tc["weight_decay"])
    total = tc["epochs"] * len(train_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lrs, total_steps=total,
                                                pct_start=min(0.3, tc["warmup_steps"] / total),
                                                anneal_strategy="cos")
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params, {len(STYLES)} styles, "
          f"{len(train_photos)} train / {len(val_photos)} val photos, {len(train_loader)} it/epoch", flush=True)

    best, step, start = float("-inf"), 0, 1
    if args.init:
        missing, unexpected = model.load_state_dict(torch.load(args.init, map_location="cpu")["model"], strict=False)
        # Allowed differences: a new training-only scene head, and a new pretrained backbone
        # (its own weights are already loaded; the init model's conv stem is dropped).
        new = ("scene.", "features.", "proj.", "pool_proj.", "mean", "std")
        if (any(not k.startswith(new) for k in missing)
                or any(not k.startswith(("stem.", "down.")) for k in unexpected)):
            raise RuntimeError(f"--init mismatch: missing {missing}, unexpected {unexpected}")
        print(f"initialized from {args.init}" + (f" ({len(missing)} new, {len(unexpected)} dropped tensors)"
                                                 if missing or unexpected else ""), flush=True)
        if args.eval_only:
            scores, _ = evaluate(model, val_loader, device, recipes, bank)
            print("  ".join(f"{k} {v:.3f}" for k, v in scores.items()), flush=True)
            return
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ck["model"])
        best, start = ck["psnr"], ck["epoch"] + 1
        for _ in range(ck["epoch"] * len(train_loader)):
            sched.step()
        step = ck["epoch"] * len(train_loader)
        print(f"resumed from {args.resume} (epoch {ck['epoch']}, val psnr {best:.2f})", flush=True)
    # Optional EMA of the weights (train.ema = decay, e.g. 0.999): evaluated and
    # saved as "model" (what every script loads); the raw weights are kept as
    # "model_raw" so --resume continues training them.
    ema = None
    if tc.get("ema"):
        ema = copy.deepcopy(model).eval()
        for p in ema.parameters():
            p.requires_grad_(False)
        if args.resume and "model_raw" in ck:
            model.load_state_dict(ck["model_raw"])
        print(f"weight EMA, decay {tc['ema']}", flush=True)
    for epoch in range(start, tc["epochs"] + 1):
        t0, running = time.time(), 0.0
        for batch in train_loader:
            weights = {"w_person": tc["w_person"], "w_skin": tc["w_skin"]} if "w_person" in tc else None
            _, inp, tgt, style, w, sc = build(batch, device, recipes, bank, weights, scene=bool(tc.get("lambda_scene")))
            out, lut, grid, scene = predict(model, inp, style, device)
            if w is None:
                l1 = F.l1_loss(out, tgt)
            else:
                l1 = ((out - tgt).abs() * w).sum() / (w.sum() * out.shape[1])
            loss = (l1 + tc["lambda_smooth"] * lut_smoothness(model.luts.basis)
                    + tc["lambda_mono"] * lut_monotonicity(lut, own_channel_only=True))
            if grid is not None:
                loss = loss + tc.get("lambda_grid", 1e-3) * grid_tv(grid)
                if tc.get("lambda_halo"):
                    loss = loss + tc["lambda_halo"] * halo(inp, out, tgt, random_shifts()).mean()
            if scene is not None and tc.get("lambda_scene"):
                scene_loss = F.binary_cross_entropy_with_logits(scene, sc)
                loss = loss + tc["lambda_scene"] * scene_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if ema is not None:
                update_ema(ema, model, min(tc["ema"], (1 + step) / (10 + step)))
            running += l1.item()
            step += 1
            if step % 50 == 0:
                writer.add_scalar("train/l1", l1.item(), step)
                writer.add_scalar("train/loss", loss.item(), step)
                writer.add_scalar("train/lr", sched.get_last_lr()[0], step)

        msg = f"epoch {epoch:3d}  train l1 {running / len(train_loader):.4f}  {time.time() - t0:5.1f}s"
        if epoch % tc["eval_every"] == 0 or epoch == tc["epochs"]:
            raw = evaluate(model, val_loader, device, recipes, bank)[0] if ema is not None else None
            scores, grid = evaluate(ema if ema is not None else model, val_loader, device, recipes, bank)
            for k, v in scores.items():
                writer.add_scalar(f"val/{k}", v, epoch)
            writer.add_image("val/input_pred_target", grid, epoch)
            msg += (f"  | val psnr {scores['psnr']:.2f} dE {scores['delta_e']:.2f}  "
                    f"styled {scores['psnr_styled']:.2f} (fixed preset {scores['preset_styled']:.2f})  "
                    f"correction {scores['psnr_none']:.2f}  (no-op {scores['no_op']:.2f})"
                    + (f"  halo {scores['halo']:.3f}" if "halo" in scores else "")
                    + (f"  scene err {scores['scene_err']:.2f}" if "scene_err" in scores else "")
                    + (f"  (raw weights {raw['psnr']:.2f})" if raw else ""))
            if raw:
                writer.add_scalar("val/psnr_raw", raw["psnr"], epoch)
            ckpt = {"model": (ema if ema is not None else model).state_dict(), "cfg": cfg, "epoch": epoch,
                    "arch": "grade_local" if arch == "local" else "grade",
                    "styles": list(STYLES), **scores}
            if ema is not None:
                ckpt["model_raw"] = model.state_dict()
            torch.save(ckpt, run_dir / "last.pt")
            if scores["psnr"] > best:
                best = scores["psnr"]
                torch.save(ckpt, run_dir / "best.pt")
                msg += "  *"
        print(msg, flush=True)

    writer.close()
    print(f"best val psnr {best:.2f} -> {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
