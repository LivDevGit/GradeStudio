"""Local finishing: what a colorist does with masks after the global look.

GradeNet v1 learned global grades only, because its targets were global:
one LUT per (photo, direction). A professional edit is a global look plus
local work, and the local work is most of what separates "a filter" from
"an edit":

  sky       recover its density and enrich it in the look's own color
            (teal for teal & orange, peach for golden hour, a darker sky
            for black & white like a red filter on film)
  subject   people get the look at reduced strength (skin stays natural)
            and a little light on them; the background is calmed so they
            stand out
  depth     aerial perspective: distant parts lose a little contrast and
            take the look's "air" tint, near parts keep their punch
  vignette  a light edge burn, held off the highlights

and the input side gets the local faults a photographer fixes with masks:

  a bright sky over a dark foreground, a backlit subject, light falling
  off across the frame (a graduated imbalance)

The masks (sky, person, depth: scripts/label_scenes.py) are used only to
build these (input, target) pairs. LocalGradeNet (grademl.local) never sees
them: it learns from the photo itself where the sky and the subject are and
how to treat them, with a bilateral grid that follows the photo's edges.

Everything runs batched on the GPU; region looks are LUTs rendered once
per direction (FinishBank).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .color import linear_to_srgb, srgb_to_linear
from .lut import DEFAULT_SIZE, apply_lut, identity_lut
from .mask import guided_filter
from .pro_looks import DIRECTIONS, ProLook, _ab, _v, render_pro_look

# Scene map channels written by scripts/label_scenes.py.
SKY, PERSON, PLANT, WATER, BUILT, DEPTH = range(6)
# Aerial haze (region_masks "far"), on the ground's own depth scale (sky excluded; 0 = the
# farthest ground, 1 = the nearest): full below FAR_DEPTH[0], none above FAR_DEPTH[1]. Only
# when the ground spans FAR_RANGE of relative depth (a real distance), with FAR_SKY share of
# sky in the frame, and faded out as a person fills FAR_PERSON of it.
# The ground's far end is its FAR_QUANTILES[0] depth quantile, not its minimum: depth blurred
# from the sky into the ground right under the horizon (a few % of it) then counts as far as
# the hills behind it, instead of being the only "far" and drawing a hazy rim.
FAR_QUANTILES = (0.15, 0.95)
FAR_DEPTH, FAR_RANGE, FAR_SKY, FAR_PERSON = (0.1, 0.45), (0.2, 0.4), (0.02, 0.08), (0.15, 0.35)


@dataclass
class Finish:
    """Local work for one direction. Amounts are 0..1 blends of the region look."""
    sky_pre: ProLook = field(default_factory=lambda: ProLook(
        ev=-0.25, highlights=-0.1, contrast=0.1, sat_shift=_v(blue=0.2, aqua=0.15)))
    sky_post: ProLook = field(default_factory=ProLook)   # tint after the look, sky only
    sky: float = 0.8
    air: tuple[float, float] = (-1.0, -4.0)               # a*b* tint of distant haze
    haze: float = 0.5                                     # aerial perspective amount
    subject_strength: float = 0.7                         # look strength on people
    subject_ev: float = 0.15                              # light on the subject
    background_ev: float = -0.15                          # calm the background (people only)
    background_sat: float = 0.92
    vignette: float = 0.25                                # EV at the corners
    skin_hue: float = 0.25                                # pull of skin toward the skin line


def _sky(ev=-0.25, hl=-0.1, c=0.1, sat=None, hue=None, temp=0.0, saturation=1.0) -> ProLook:
    return ProLook(ev=ev, highlights=hl, contrast=c, temp=temp, saturation=saturation,
                   sat_shift=sat if sat is not None else _v(blue=0.2, aqua=0.15),
                   hue_shift=hue if hue is not None else torch.zeros(8))


FINISHES: dict[str, Finish] = {
    # "none": a natural pro edit: sky and subject balanced, nothing stylized.
    "none": Finish(sky_pre=_sky(ev=-0.2, c=0.05, sat=_v(blue=0.1, aqua=0.08)), sky=0.7, haze=0.0,
                   subject_strength=1.0, subject_ev=0.12, background_ev=-0.08, background_sat=0.97,
                   vignette=0.0),
    "teal_orange": Finish(sky_pre=_sky(ev=-0.3, sat=_v(blue=0.3, aqua=0.3), hue=_v(blue=-15)),
                          sky_post=ProLook(high_tint=_ab(-6, -4), mid_tint=_ab(-6, -6)),
                          air=(-4.0, -6.0), haze=0.6, vignette=0.3),
    "golden_hour": Finish(sky_pre=_sky(ev=-0.2, temp=0.08, sat=_v(orange=0.3, yellow=0.2, blue=0.05)),
                          sky_post=ProLook(high_tint=_ab(6, 12), mid_tint=_ab(4, 8)),
                          air=(3.0, 8.0), haze=0.7, vignette=0.25),
    "portra": Finish(sky_pre=_sky(ev=-0.12, c=0.0, sat=_v(blue=-0.1, aqua=0.05), hue=_v(blue=-10)),
                     air=(1.0, 3.0), haze=0.4, subject_strength=0.8, vignette=0.15),
    "fuji_chrome": Finish(sky_pre=_sky(ev=-0.35, c=0.15, sat=_v(blue=0.15, aqua=0.1)),
                          air=(-2.0, -5.0), haze=0.4, vignette=0.3),
    "cinestill_night": Finish(sky_pre=_sky(ev=-0.25, temp=-0.08, sat=_v(blue=0.15)),
                              sky_post=ProLook(mid_tint=_ab(-2, -8)),
                              air=(-3.0, -8.0), haze=0.3, vignette=0.35),
    # The recipe is already -0.3 EV overall; the sky gets -0.25 EV more, not -0.4.
    "moody_green": Finish(sky_pre=_sky(ev=-0.25, c=0.15, saturation=0.7, sat=torch.zeros(8)),
                          air=(-3.0, -1.0), haze=0.6, background_ev=-0.25, vignette=0.45),
    "matte_pastel": Finish(sky_pre=_sky(ev=-0.05, hl=-0.08, c=-0.05, saturation=0.85, sat=torch.zeros(8)),
                           sky_post=ProLook(high_tint=_ab(5, 1)),
                           air=(2.0, -2.0), haze=0.5, subject_ev=0.1, vignette=0.1),
    "bleach_bypass": Finish(sky_pre=_sky(ev=-0.4, c=0.25, saturation=0.8, sat=torch.zeros(8)),
                            air=(-1.0, -2.0), haze=0.3, background_ev=-0.25, vignette=0.4),
    # The recipe already saturates blue and aqua; the sky pass only adds a little.
    "vibrant_travel": Finish(sky_pre=_sky(ev=-0.35, c=0.15, sat=_v(blue=0.15, aqua=0.15)),
                             air=(-2.0, -5.0), haze=0.3, subject_strength=0.75, vignette=0.2),
    "autumn": Finish(sky_pre=_sky(ev=-0.2, temp=0.05, sat=_v(blue=0.1)),
                     sky_post=ProLook(high_tint=_ab(3, 6)), air=(3.0, 7.0), haze=0.6, vignette=0.3),
    "neon_night": Finish(sky_pre=_sky(ev=-0.25, sat=_v(blue=0.3, purple=0.3), hue=_v(blue=20)),
                         sky_post=ProLook(mid_tint=_ab(8, -10), high_tint=_ab(6, -8)),
                         air=(6.0, -8.0), haze=0.4, vignette=0.4),
    # Darkening blue *before* the mono conversion: a red filter on B&W film.
    "bw_toned": Finish(sky_pre=ProLook(ev=-0.3, contrast=0.15, lum_shift=_v(blue=-25, aqua=-15)),
                       air=(0.0, 0.0), haze=0.4, subject_strength=0.9, vignette=0.4),
    "vintage_70s": Finish(sky_pre=_sky(ev=-0.1, c=-0.05, saturation=0.75, sat=torch.zeros(8)),
                          sky_post=ProLook(high_tint=_ab(3, 10)), air=(3.0, 8.0), haze=0.6, vignette=0.3),
    "nordic_cool": Finish(sky_pre=_sky(ev=-0.2, temp=-0.05, sat=_v(blue=0.1)),
                          air=(-2.0, -6.0), haze=0.6, vignette=0.2),
}
assert set(FINISHES) == {"none", *DIRECTIONS}


class FinishBank:
    """Every direction's region looks as stacked LUTs, indexed by style
    (grademl.grade.STYLES order: "none", then DIRECTIONS)."""

    def __init__(self, styles: tuple[str, ...], size: int = DEFAULT_SIZE, device=None):
        fin = [FINISHES[s] for s in styles]
        self.sky_pre = torch.stack([render_pro_look(f.sky_pre, size) for f in fin]).to(device)
        self.sky_post = torch.stack([render_pro_look(f.sky_post, size) for f in fin]).to(device)
        haze = [ProLook(contrast=-0.15, black_lift=0.04, saturation=0.85, mid_tint=_ab(*f.air),
                        high_tint=_ab(*f.air)) for f in fin]
        self.haze = torch.stack([render_pro_look(h, size) for h in haze]).to(device)
        bg = [ProLook(ev=f.background_ev, saturation=f.background_sat, contrast=-0.05) for f in fin]
        self.background = torch.stack([render_pro_look(b, size) for b in bg]).to(device)

        def col(name):
            return torch.tensor([getattr(f, name) for f in fin], device=device, dtype=torch.float32)

        self.sky, self.haze_amt, self.vignette = col("sky"), col("haze"), col("vignette")
        self.subject_strength, self.subject_ev = col("subject_strength"), col("subject_ev")
        self.skin_hue = col("skin_hue")
        self.mono = torch.tensor([float(s == "bw_toned") for s in styles], device=device)


# ---------------------------------------------------------------- masks


def smoothstep(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    t = ((x - lo) / (hi - lo)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def refine(mask: torch.Tensor, img: torch.Tensor, r: int = 4, eps: float = 1e-3) -> torch.Tensor:
    """Snap soft masks (B, C, H, W) to the photo's edges (gray guided filter)."""
    guide = (img * torch.tensor([0.2126, 0.7152, 0.0722], device=img.device).view(1, 3, 1, 1)).sum(1, keepdim=True)
    out = [guided_filter(mask[:, c:c + 1], guide, r, eps) for c in range(mask.shape[1])]
    return torch.cat(out, 1).clamp(0, 1)


def skin_likelihood(img: torch.Tensor) -> torch.Tensor:
    """(B, 3, H, W) -> (B, 1, H, W) soft "skin colored" in [0, 1]: Lab hue
    20..80 degrees, chroma 8..50, L* 20..95 (all skin tones), with soft edges."""
    from .color import rgb_to_lab

    lab = rgb_to_lab(img.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    L, a, b = lab[:, :1], lab[:, 1:2], lab[:, 2:3]
    c = torch.sqrt(a**2 + b**2)
    h = torch.rad2deg(torch.atan2(b, a)) % 360

    def band(x, lo, hi, soft):
        return smoothstep(x, lo - soft, lo + soft) * (1 - smoothstep(x, hi - soft, hi + soft))

    return band(h, 20, 80, 8) * band(c, 8, 50, 4) * band(L, 20, 95, 5)


def region_masks(maps: torch.Tensor, img: torch.Tensor) -> dict[str, torch.Tensor]:
    """Scene maps (B, 6, H, W) in [0, 1] at the photo's size -> soft masks
    (B, 1, H, W): sky, person, skin (person and skin colored), far (distant,
    not sky), and whether the photo has a person at all (B,).

    far is where aerial haze goes. The depth maps are relative (each photo's
    own nearest..farthest is 1..0), so depth alone called ~40% of every photo
    "far", the back wall of a room included. Haze now needs real distance:
    the farthest band of the *ground* (sky excluded, so distant hills are
    far, not middle distance; and pixels whose depth the sky blurred into
    count as far like the hills behind them, so the horizon gets no rim),
    a ground with real depth spread, sky in the frame (outdoors), and no
    close-up of a person."""
    sky = smoothstep(maps[:, SKY:SKY + 1], 0.3, 0.7)
    person = smoothstep(maps[:, PERSON:PERSON + 1], 0.3, 0.7)
    sky, person = refine(torch.cat([sky, person], 1), img).split(1, 1)
    depth = maps[:, DEPTH:DEPTH + 1].clamp(0, 1)  # antialiased resizing can overshoot
    ground = depth.flatten(1).masked_fill(sky.flatten(1) > 0.5, float("nan"))
    q = torch.nanquantile(ground, torch.tensor(FAR_QUANTILES, device=depth.device), dim=1)
    q = q.nan_to_num(0.0).T.reshape(-1, 2, 1, 1, 1)                  # no ground at all: no spread
    lo, spread = q[:, 0], q[:, 1] - q[:, 0]
    t = ((depth - lo) / spread.clamp_min(1e-3)).clamp(0, 1)          # the ground's own near..far
    outdoors = smoothstep(sky.mean((1, 2, 3), keepdim=True), FAR_SKY[0], FAR_SKY[1])
    not_close = 1 - smoothstep(person.mean((1, 2, 3), keepdim=True), FAR_PERSON[0], FAR_PERSON[1])
    deep = smoothstep(spread, FAR_RANGE[0], FAR_RANGE[1])
    far = (1 - smoothstep(t, FAR_DEPTH[0], FAR_DEPTH[1])) * (1 - sky) * (1 - person) * outdoors * not_close * deep
    has_person = (person.mean((1, 2, 3)) > 0.03).float()
    skin = person * skin_likelihood(img)
    return {"sky": sky, "person": person, "skin": skin, "far": far, "has_person": has_person}


def vignette_map(b: int, h: int, w: int, device) -> torch.Tensor:
    """(B, 1, H, W): 0 in the middle, 1 in the corners, aspect-aware."""
    ys = torch.linspace(-1, 1, h, device=device)[:, None]
    xs = torch.linspace(-1, 1, w, device=device)[None]
    r2 = (xs**2 + ys**2) / 2
    return (r2**1.25).expand(b, 1, h, w)


# ---------------------------------------------------------------- operations


def _bl(x: torch.Tensor) -> torch.Tensor:
    return x.view(-1, 1, 1, 1)


def mix(a: torch.Tensor, b: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Mask blend in linear light (as compose.blend)."""
    return linear_to_srgb((srgb_to_linear(a) * (1 - m) + srgb_to_linear(b) * m).clamp(0, 1))


def gain(img: torch.Tensor, ev: torch.Tensor) -> torch.Tensor:
    """Exposure change ev (B, 1, H, W), in linear light."""
    return linear_to_srgb((srgb_to_linear(img) * torch.exp2(ev)).clamp(0, 1))


def finish(photo: torch.Tensor, look: torch.Tensor, style: torch.Tensor, maps: torch.Tensor,
           bank: FinishBank) -> torch.Tensor:
    """The finished photo: global look plus local work.

    photo (B, 3, H, W) clean; look (B, 3, D, D, D) the global look LUT
    (identity for "none"); style (B,) index into the bank; maps (B, 6, H, W).
    """
    m = region_masks(maps, photo)
    ident = identity_lut(look.shape[-1], device=photo.device)

    # 1. Before the look: sky density + color (pre-look so B&W gets a filter
    #    effect) and light on the subject.
    pre = mix(photo, apply_lut(photo, bank.sky_pre[style]), m["sky"] * _bl(bank.sky[style]))
    pre = gain(pre, m["person"] * _bl(bank.subject_ev[style]))

    # 2. The look, gentler on people.
    graded = apply_lut(pre, look)
    s = _bl(bank.subject_strength[style]).view(-1, 1, 1, 1, 1)
    soft_look = ident + s * (look - ident)
    graded = mix(graded, apply_lut(pre, soft_look), m["person"])

    # 3. Skin: whatever the look did, faces keep a natural skin tone.
    graded = mix(graded, skin_finish(graded, photo, _bl(bank.skin_hue[style]), _bl(bank.mono[style])),
                 m["skin"])

    # 4. After the look: sky tint, aerial perspective, calmer background
    #    behind people, vignette held off the highlights.
    graded = mix(graded, apply_lut(graded, bank.sky_post[style]), m["sky"] * _bl(bank.sky[style]))
    graded = mix(graded, apply_lut(graded, bank.haze[style]), m["far"] * _bl(bank.haze_amt[style]))
    bg = (1 - m["person"]) * _bl(m["has_person"])
    graded = mix(graded, apply_lut(graded, bank.background[style]), bg)
    lum = (graded * torch.tensor([0.2126, 0.7152, 0.0722], device=photo.device).view(1, 3, 1, 1)).sum(1, keepdim=True)
    v = vignette_map(*photo.shape[:1], *photo.shape[2:], photo.device) * (1 - 0.6 * lum**2)
    return gain(graded, -v * _bl(bank.vignette[style])).clamp(0, 1)


SKIN_HUE = 55.0  # Lab hue of the "skin line" (degrees): where natural skin tones of every depth sit


def skin_finish(graded: torch.Tensor, photo: torch.Tensor, hue_pull: torch.Tensor,
                mono: torch.Tensor) -> torch.Tensor:
    """What a retoucher does to skin after a grade, per pixel:
      hue      halfway back from the graded hue to the photo's own skin hue
               (the look still shows on skin, e.g. warmer for teal & orange),
               then hue_pull of the rest of the way to the skin line: no
               green, gray-orange or magenta faces
      chroma   halfway back to the photo's (the look may move skin, not paint it)
      light    +3 L* for every skin tone alike (light on the face; no tone is
               treated as one to "correct")
    mono (1 for B&W looks): keep the graded color (gray) and only add light.
    """
    from .color import lab_to_rgb, rgb_to_lab

    g = rgb_to_lab(graded.permute(0, 2, 3, 1))
    o = rgb_to_lab(photo.permute(0, 2, 3, 1))
    hg, ho = torch.atan2(g[..., 2], g[..., 1]), torch.atan2(o[..., 2], o[..., 1])
    target = torch.deg2rad(torch.tensor(SKIN_HUE, device=photo.device))
    def toward(a, b, t):  # angle a moved t of the way to b, the short way round
        return a + t * torch.atan2(torch.sin(b - a), torch.cos(b - a))

    h = toward(hg, ho, 0.5)
    h = toward(h, target, hue_pull.view(-1, 1, 1))
    cg, co = g[..., 1:].norm(dim=-1), o[..., 1:].norm(dim=-1)
    c = 0.5 * (cg + co)
    L = g[..., 0] + 3.0
    out = torch.stack([L, c * torch.cos(h), c * torch.sin(h)], -1)
    m = mono.view(-1, 1, 1, 1)
    out = torch.cat([out[..., :1], out[..., 1:] * (1 - m) + g[..., 1:] * m], -1)
    return lab_to_rgb(out).permute(0, 3, 1, 2)


# ---------------------------------------------------------------- local faults


N_FAULT = 8  # sky_ev, ground_ev, subject_ev, grad_ev, grad_angle, grad_pos, subject cast a*, b*

# Casts that land on people only: light bounced off foliage, open shade under
# a blue sky, magenta from mixed artificial light, warm reflected light.
SUBJECT_CASTS = ((-9.0, 4.0), (-2.0, -10.0), (9.0, -4.0), (4.0, 9.0))


def random_local_fault(rng: random.Random, p: float = 0.6) -> torch.Tensor:
    """Parameters of the local exposure faults a photographer fixes with
    masks (each present with some probability; p=0 for none):
      sky_ev     sky brighter than the scene (bright sky, dark ground)
      ground_ev  everything but the sky darker
      subject_ev a backlit, underexposed subject
      grad_*     light falling off across the frame (a graduated imbalance)
      cast       a color cast on the subject only (SUBJECT_CASTS, scaled)
    """
    if rng.random() > p:
        return torch.zeros(N_FAULT)
    cast = (0.0, 0.0)
    if rng.random() < 0.35:
        a, b = rng.choice(SUBJECT_CASTS)
        k = rng.uniform(0.5, 1.2)
        cast = (a * k, b * k)
    sky = rng.uniform(0.2, 0.8) if rng.random() < 0.5 else 0.0
    ground = -rng.uniform(0.2, 0.6) if rng.random() < 0.4 else 0.0
    subject = -rng.uniform(0.3, 0.8) if rng.random() < 0.4 else 0.0
    grad = rng.choice([-1, 1]) * rng.uniform(0.25, 0.7) if rng.random() < 0.35 else 0.0
    return torch.tensor([sky, ground, subject, grad, rng.uniform(0, 2 * math.pi), rng.uniform(-0.4, 0.4), *cast])


def apply_local_fault(photo: torch.Tensor, params: torch.Tensor, maps: torch.Tensor) -> torch.Tensor:
    """photo (B, 3, H, W), params (B, N_FAULT), maps (B, 6, H, W)."""
    if not params.abs().any():
        return photo
    m = region_masks(maps, photo)
    b, _, h, w = photo.shape
    ys = torch.linspace(-1, 1, h, device=photo.device)[:, None]
    xs = torch.linspace(-1, 1, w, device=photo.device)[None]
    ang, pos = params[:, 4].view(-1, 1, 1), params[:, 5].view(-1, 1, 1)
    proj = xs * torch.cos(ang) + ys * torch.sin(ang)                  # (B, H, W)
    grad = torch.sigmoid((proj - pos) / 0.25)[:, None]
    ev = (m["sky"] * _bl(params[:, 0]) + (1 - m["sky"]) * _bl(params[:, 1])
          + m["person"] * _bl(params[:, 2]) + grad * _bl(params[:, 3]))
    out = gain(photo, ev)
    if params[:, 6:8].abs().any():
        from .color import lab_to_rgb, rgb_to_lab

        lab = rgb_to_lab(out.permute(0, 2, 3, 1))
        shift = torch.cat([torch.zeros_like(params[:, :1]), params[:, 6:8]], 1).view(-1, 1, 1, 3)
        cast = lab_to_rgb(lab + shift).permute(0, 3, 1, 2)
        out = mix(out, cast, m["person"])
    return out


# ---------------------------------------------------------------- training data


def load_maps(path, size: tuple[int, int]) -> torch.Tensor:
    """Scene maps (.npz from label_scenes.py) as (6, H, W) float in [0, 1] at `size`."""
    import numpy as np

    maps = torch.from_numpy(np.load(path)["maps"]).float() / 255
    return F.interpolate(maps[None], size=size, mode="bilinear", align_corners=False)[0]


class LocalGradePairs(torch.utils.data.Dataset):
    """(photo 256px, scene maps 256px, global fault LUT, local fault params, style).

    Photos without scene maps are skipped. Faults, the look and the local
    finishing are applied on the GPU (make_local_batch).
    """

    def __init__(self, images: list, maps_dir, train: bool = True, length: int | None = None,
                 render_size: int = 17, p_clean: float = 0.15, p_none: float = 0.25,
                 p_local: float = 0.6, p_person_crop: float = 0.0, seed: int = 0):
        from pathlib import Path

        # maps_dir: one folder, or {image folder: maps folder} when photos come
        # from several sources (Unsplash + Open Images people).
        self.maps_dirs = ({Path(k): Path(v) for k, v in maps_dir.items()} if isinstance(maps_dir, dict)
                          else None)
        self.maps_dir = None if self.maps_dirs else Path(maps_dir)
        self.images = [p for p in images if self.maps_path(p).exists()]
        self.train = train
        self.length = length or len(self.images)
        self.render_size, self.p_clean, self.p_none, self.p_local, self.seed = (
            render_size, p_clean, p_none, p_local, seed)
        self.p_person_crop = p_person_crop
        cov = {}
        for folder in {p.parent for p in self.images}:
            group = [p for p in self.images if p.parent == folder]
            cov.update(zip(group, person_coverage(self.maps_path(group[0]).parent, group)))
        self.coverage = [cov[p] for p in self.images]

    def maps_path(self, image):
        from pathlib import Path

        folder = self.maps_dirs[Path(image).parent] if self.maps_dirs else self.maps_dir
        return folder / f"{Path(image).stem}.npz"

    def sample_weights(self, person_boost: float) -> torch.Tensor:
        """Per-photo sampling weights: photos with a person (> 3% of the
        frame) person_boost times as likely (people are ~10% of Unsplash)."""
        return torch.tensor([person_boost if c > 0.03 else 1.0 for c in self.coverage])

    def _person_box(self, maps: torch.Tensor, rng: random.Random):
        """A crop (top, left, h, w) around the person (bounding box grown 1.3-2.2x), or None."""
        ys, xs = torch.nonzero(maps[PERSON] > 0.5, as_tuple=True)
        if len(ys) < 50:
            return None
        h, w = maps.shape[1:]
        cy, cx = (ys.min() + ys.max()).item() / 2, (xs.min() + xs.max()).item() / 2
        k = rng.uniform(1.3, 2.2)
        bh = min(h, max(64, round((ys.max() - ys.min()).item() * k)))
        bw = min(w, max(64, round((xs.max() - xs.min()).item() * k)))
        bh, bw = min(h, max(bh, round(0.75 * bw))), min(w, max(bw, round(0.75 * bh)))  # aspect 3:4..4:3
        t = int(min(max(cy - bh / 2, 0), h - bh))
        l = int(min(max(cx - bw / 2, 0), w - bw))
        return t, l, bh, bw

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, i: int):
        from .data import load_rgb, random_crop_box, resize
        from .grade import STYLES, random_fault

        rng = random.Random() if self.train else random.Random(self.seed * 1_000_003 + i)
        path = self.images[i % len(self.images)]
        img = load_rgb(path)
        maps = load_maps(self.maps_path(path), img.shape[1:])
        if self.train:
            box = None
            if self.coverage[i % len(self.images)] > 0.03 and rng.random() < self.p_person_crop:
                box = self._person_box(maps, rng)
            t, l, h, w = box or random_crop_box(*img.shape[1:])
            img, maps = img[:, t:t + h, l:l + w], maps[:, t:t + h, l:l + w]
            if rng.random() < 0.5:
                img, maps = img.flip(-1), maps.flip(-1)
        clean = rng.random() < self.p_clean
        fault = identity_lut(self.render_size) if clean else render_pro_look(random_fault(rng), self.render_size)
        local = torch.zeros(N_FAULT) if clean else random_local_fault(rng, self.p_local)
        style = 0 if rng.random() < self.p_none else rng.randrange(1, len(STYLES))
        return resize(img), resize(maps), fault, local, style


def person_coverage(maps_dir, images: list) -> list[float]:
    """Share of each photo covered by a person (scene map > 0.5), cached in
    maps_dir/person_coverage.json."""
    import json
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np

    cache = maps_dir / "person_coverage.json"
    known = json.loads(cache.read_text()) if cache.exists() else {}
    missing = [p for p in images if p.stem not in known]
    if missing:
        def cov(p):
            return p.stem, float((np.load(maps_dir / f"{p.stem}.npz")["maps"][PERSON] > 127).mean())

        with ThreadPoolExecutor(16) as ex:
            known.update(dict(ex.map(cov, missing)))
        cache.write_text(json.dumps(known))
    return [known[p.stem] for p in images]


def loss_weights(maps: torch.Tensor, photo: torch.Tensor, w_person: float = 3.0,
                 w_skin: float = 2.0) -> torch.Tensor:
    """(B, 1, H, W) per-pixel loss weights: people and their skin count more
    (they cover few pixels but are what viewers look at first)."""
    m = region_masks(maps, photo)
    return 1 + w_person * m["person"] + w_skin * m["skin"]


SCENE_CHANNELS = ("sky", "person", "plant", "water", "built", "depth", "skin")


def scene_targets(maps: torch.Tensor, photo: torch.Tensor, size: int) -> torch.Tensor:
    """Targets for GradeNet-L's training-only scene head: the six scene maps
    and the skin mask (region_masks on the clean photo), area-averaged to
    size x size. (B, 6, H, W), (B, 3, H, W) -> (B, 7, size, size) in [0, 1]."""
    skin = region_masks(maps, photo)["skin"]
    return F.adaptive_avg_pool2d(torch.cat([maps.clamp(0, 1), skin], 1), size)


def make_local_batch(photo, maps, fault, local, style, recipes, bank: FinishBank):
    """(input, target) on the GPU: the photo with local and global faults,
    and the finished photo (look + local finishing)."""
    from .grade import backed_off_looks

    size = recipes.shape[-1]
    fault = F.interpolate(fault, size=(size,) * 3, mode="trilinear", align_corners=True)
    inp = apply_lut(apply_local_fault(photo, local, maps), fault).clamp(0, 1)
    look = backed_off_looks(photo, style, recipes)
    return inp, finish(photo, look, style, maps, bank)
