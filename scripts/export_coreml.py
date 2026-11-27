"""Export a LUT network to Core ML (.mlpackage).

The model takes 256x256 RGB image(s) and outputs the LUT (1, 3, D, D, D),
layout lut[c, b, g, r]. Applying it to the full-resolution photo is done in
the app (Metal / CIColorCube), not in the model.

Also writes <name>.testvec.npz (inputs + PyTorch output) so the Mac side can
check that Core ML predictions match PyTorch.

GradeNet (--model grade) takes the photo plus a `style` one-hot (1, S) in
the order of grademl.grade.STYLES ("none" first); the order is also written
to <name>.styles.json for the app.

GradeNet-L (--model grade_local, grademl.local) takes the same inputs and
outputs `luts` (K, 3, D, D, D) and `grid` (1, K, G, 16, 16): the app applies
the K LUTs (CIColorCube) and blends them per pixel with the bilateral grid
(ios/LocalGrade.ci.metal, packing as grademl.local.pack_grid).

GradeNet-L can also be exported in two parts (--split), so the app runs the
style-independent part once per photo and only the small head per style:
  grade_local_shared  content (image) -> feat (1, C, 16, 16), glob (1, D)
  grade_local_head    feat, glob, style (1 or 15 one-hot rows) -> luts (S*K, 3, D, D, D),
                      grid (S, K, G, 16, 16)
Same math as the single model (grademl.local.LocalGradeNet.shared / .head).

MatchNet-L (--model match_local, grademl.local.MatchLocalNet) takes
`content` and `reference` and outputs `luts` + `grid` the same way:
content-aware matching (sky to sky, skin to skin) rendered by the same kernel.

Usage:
  python scripts/export_coreml.py --model match              # untrained, randomized head
  python scripts/export_coreml.py --model adaptive --ckpt runs/x/best.pt
  python scripts/export_coreml.py --model grade --ckpt runs/grade_v1/best.pt
  python scripts/export_coreml.py --model grade_local --ckpt runs/grade_local_v1/best.pt
  python scripts/export_coreml.py --model grade_local --ckpt runs/grade_local_v8/best.pt --split
  python scripts/export_coreml.py --model match_local --ckpt runs/match_local_v1/best.pt
"""
import argparse
import json
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

from grademl.grade import STYLES
from grademl.local import LocalGradeNet, MatchLocalNet
from grademl.model import INPUT_SIZE, AdaptiveLUTNet, GradeNet, MatchLUTNet

REPO = Path(__file__).resolve().parents[1]


class FlatLocal(torch.nn.Module):
    """Local nets with the LUTs as (K, 3, D, D, D): Core ML tensors are rank <= 5."""

    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net

    def forward(self, image, second):  # style one-hot (GradeNet-L) or reference image (MatchNet-L)
        return self.net(image, second, flat=True)


def build(kind: str, ckpt: str | None) -> torch.nn.Module:
    if kind == "grade":
        cls = lambda **kw: GradeNet(len(STYLES), **kw)  # noqa: E731
    elif kind == "grade_local":
        cls = lambda **kw: LocalGradeNet(cond_dim=len(STYLES), **kw)  # noqa: E731
    elif kind == "match_local":
        cls = MatchLocalNet
    else:
        cls = AdaptiveLUTNet if kind == "adaptive" else MatchLUTNet
    if ckpt:
        state = torch.load(ckpt, map_location="cpu")
        if kind.startswith("grade") and state.get("styles") != list(STYLES):
            raise SystemExit(f"{ckpt} was trained with styles {state.get('styles')}, code has {list(STYLES)}")
        model = cls(**state["cfg"]["model"])
        model.load_state_dict(state["model"])
    else:
        # Untrained nets output a constant identity LUT (zero bases), which
        # would make the parity check meaningless. Randomize the bases so the
        # output actually depends on the inputs.
        model = cls()
        torch.manual_seed(0)
        with torch.no_grad():
            model.luts.basis.normal_(std=0.05)
            if kind.endswith("_local"):
                model.grid_head[-1].weight.normal_(std=0.05)
    model = model.eval()
    return FlatLocal(model).eval() if kind.endswith("_local") else model


class _Shared(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image):
        return self.net.shared(image)


class _Head(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, feat, glob, style):
        return self.net.head(feat, glob, style, flat=True)


def _save(mlmodel, out: Path, stem: str, ckpt, description: str, vectors: dict) -> None:
    mlmodel.short_description = description
    if ckpt:
        mlmodel.version = Path(ckpt).parent.name
    path = out / f"{stem}.mlpackage"
    mlmodel.save(str(path))
    np.savez_compressed(out / f"{stem}.testvec.npz", **vectors)
    ops = sorted({op.op_type for f in mlmodel._mil_program.functions.values() for op in f.operations})
    size_mb = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6
    print(f"saved {path}  ({size_mb:.1f} MB)")
    print(f"MIL ops: {', '.join(ops)}")


def export_split(net: LocalGradeNet, args) -> None:
    """GradeNet-L as grade_local_shared (once per photo) + grade_local_head (per style)."""
    precision = ct.precision.FLOAT32 if args.fp32 else ct.precision.FLOAT16
    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, (INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
    x = torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255
    styles = np.eye(len(STYLES), dtype=np.float32)                      # every style: the editor's batch
    with torch.no_grad():
        feat, glob = net.shared(x)
        luts, grid = net.head(feat, glob, torch.from_numpy(styles), flat=True)
        shared = torch.jit.trace(_Shared(net).eval(), (x,))
        head = torch.jit.trace(_Head(net).eval(), (feat, glob, torch.from_numpy(styles)))
    args.out.mkdir(parents=True, exist_ok=True)
    k, g = grid.shape[1], grid.shape[2]

    m = ct.convert(shared, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS17,
                   compute_precision=precision,
                   inputs=[ct.ImageType(name="content", shape=(1, 3, INPUT_SIZE, INPUT_SIZE), scale=1 / 255.0,
                                        color_layout=ct.colorlayout.RGB)],
                   outputs=[ct.TensorType(name="feat"), ct.TensorType(name="glob")])
    _save(m, args.out, "grade_local_shared", args.ckpt,
          f"GradeNet-L, part 1 of 2 (once per photo): 256x256 photo -> feat {tuple(feat.shape)} and glob "
          f"{tuple(glob.shape)} for grade_local_head.",
          {"content": image, "expected_feat": feat.numpy(), "expected_glob": glob.numpy()})

    # The style batch is 1 (one look) or every style at once (the editor); enumerated
    # shapes keep the model eligible for the Neural Engine.
    style_shape = ct.EnumeratedShapes(shapes=[(1, len(STYLES)), (len(STYLES), len(STYLES))])
    m = ct.convert(head, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS17,
                   compute_precision=precision,
                   inputs=[ct.TensorType(name="feat", shape=tuple(feat.shape)),
                           ct.TensorType(name="glob", shape=tuple(glob.shape)),
                           ct.TensorType(name="style", shape=style_shape)],
                   outputs=[ct.TensorType(name="luts"), ct.TensorType(name="grid")])
    _save(m, args.out, "grade_local_head", args.ckpt,
          f"GradeNet-L, part 2 of 2 (per style): feat + glob from grade_local_shared and S style one-hots "
          f"(S = 1 or {len(STYLES)}; order {', '.join(STYLES)}) -> luts (S*{k}, 3, D, D, D), layout "
          f"lut[c,b,g,r], rows s*{k}..s*{k}+{k - 1} for style row s, and grid (S, {k}, {g}, 16, 16); "
          "render as the single grade_local_lut model.",
          {"feat": feat.numpy(), "glob": glob.numpy(), "style": styles,
           "expected_luts": luts.numpy(), "expected_grid": grid.numpy()})
    (args.out / "grade_local_lut.styles.json").write_text(json.dumps(list(STYLES)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["adaptive", "match", "grade", "grade_local", "match_local"], default="match")
    ap.add_argument("--ckpt")
    ap.add_argument("--out", type=Path, default=REPO / "exports")
    ap.add_argument("--fp32", action="store_true", help="keep float32 compute (default float16)")
    ap.add_argument("--split", action="store_true", help="grade_local only: export the per-photo shared "
                    "part and the per-style head as two models")
    args = ap.parse_args()

    model = build(args.model, args.ckpt)
    if args.split:
        if args.model != "grade_local":
            raise SystemExit("--split is for --model grade_local")
        return export_split(model.net, args)
    names = ["content", "reference"] if args.model in ("match", "match_local") else ["content"]

    # uint8 test images, exactly what the app feeds through the ImageType.
    rng = np.random.default_rng(1)
    images = [rng.integers(0, 256, (INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8) for _ in names]
    examples = tuple(torch.from_numpy(im).permute(2, 0, 1)[None].float() / 255 for im in images)
    extra = {}
    if args.model.startswith("grade"):
        style = np.zeros((1, len(STYLES)), dtype=np.float32)
        style[0, STYLES.index("portra")] = 1
        extra["style"] = style
        examples = examples + (torch.from_numpy(style),)
    with torch.no_grad():
        traced = torch.jit.trace(model, examples)
        out = model(*examples)
    # Two-head match models return (look, match).
    outs = out if isinstance(out, tuple) else (out,)
    if args.model.endswith("_local"):
        out_names = ["luts", "grid"]
    else:
        out_names = ["lut_look", "lut_match"] if len(outs) == 2 else ["lut"]
    expected = {f"expected_{n}": o.numpy() for n, o in zip(out_names, outs)}

    # ImageType: the app passes a 256x256 CVPixelBuffer directly; Core ML
    # scales 0..255 -> 0..1 to match training.
    inputs = [
        ct.ImageType(name=n, shape=(1, 3, INPUT_SIZE, INPUT_SIZE), scale=1 / 255.0,
                     color_layout=ct.colorlayout.RGB)
        for n in names
    ]
    if args.model.startswith("grade"):
        inputs.append(ct.TensorType(name="style", shape=(1, len(STYLES))))
    mlmodel = ct.convert(
        traced,
        inputs=inputs,
        outputs=[ct.TensorType(name=n) for n in out_names],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=ct.precision.FLOAT32 if args.fp32 else ct.precision.FLOAT16,
    )
    if args.model == "match_local":
        k, g = outs[1].shape[1], outs[1].shape[2]
        mlmodel.short_description = (
            f"MatchNet-L: content-aware match of `content` to `reference` as {k} 3D LUTs (K,3,D,D,D), "
            f"layout lut[c,b,g,r], and a bilateral weight grid (1,{k},{g},16,16) over (luma, y, x); "
            "render as GradeNet-L (ios/LocalGrade.ci.metal)."
        )
    elif args.model == "grade_local":
        k, g = outs[1].shape[1], outs[1].shape[2]
        mlmodel.short_description = (
            f"GradeNet-L: {k} 3D LUTs (K,3,D,D,D), layout lut[c,b,g,r], and a bilateral weight grid "
            f"(1,{k},{g},16,16) over (luma, y, x): weights = softmax_k(grid sliced at each pixel's "
            f"(x, y, luma)), output = sum_k weights_k * LUT_k(pixel). Style one-hot (1,{len(STYLES)}): "
            f"{', '.join(STYLES)}."
        )
    elif args.model == "grade":
        mlmodel.short_description = (
            "GradeNet: 3D LUT (1,3,D,D,D), layout lut[c,b,g,r], that corrects and grades this 256x256 "
            f"photo in the style given as a one-hot (1,{len(STYLES)}): {', '.join(STYLES)}."
        )
    else:
        mlmodel.short_description = (
            "Predicts 3D LUT(s) (1,3,D,D,D), layout lut[c,b,g,r], from 256x256 RGB input(s). "
            "lut_look: the reference's grade only; lut_match: also matches its colors. "
            "Blend lut_look -> lut_match for a 'match strength' slider."
        )

    # The training run, so the app can log which weights it shipped:
    # model.modelDescription.metadata[.versionString]
    if args.ckpt:
        mlmodel.version = Path(args.ckpt).parent.name

    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.model}_lut"
    path = args.out / f"{stem}.mlpackage"
    mlmodel.save(str(path))

    np.savez_compressed(args.out / f"{stem}.testvec.npz", **expected, **dict(zip(names, images)), **extra)
    if args.model.startswith("grade"):
        (args.out / f"{stem}.styles.json").write_text(json.dumps(list(STYLES)))

    ops = sorted({op.op_type for f in mlmodel._mil_program.functions.values() for op in f.operations})
    n_params = sum(p.numel() for p in model.parameters())
    size_mb = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6
    print(f"saved {path}  ({size_mb:.1f} MB, {n_params / 1e3:.0f}K params)")
    print(f"MIL ops: {', '.join(ops)}")


if __name__ == "__main__":
    main()
