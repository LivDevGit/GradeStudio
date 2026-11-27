import random

import torch

from grademl.grade import STYLES
from grademl.local_looks import (FINISHES, N_FAULT, FinishBank, apply_local_fault, finish, random_local_fault,
                                 region_masks)
from grademl.lut import identity_lut


def _maps(sky_rows: int = 8, depth: float = 0.5) -> torch.Tensor:
    m = torch.zeros(1, 6, 32, 32)
    m[:, 0, :sky_rows] = 1.0      # sky on top
    m[:, 5] = depth
    return m


def test_every_style_has_a_finish():
    assert set(FINISHES) == set(STYLES)


def test_sky_is_deepened_only_where_the_sky_is():
    bank = FinishBank(STYLES, 17)
    photo = torch.full((1, 3, 32, 32), 0.7)
    out = finish(photo, identity_lut(17)[None], torch.tensor([0]), _maps(), bank)
    sky, ground = out[0, :, :6].mean(), out[0, :, 20:].mean()
    assert sky < 0.69                      # "none" still recovers the sky
    assert (ground - 0.7).abs() < 0.02     # and leaves the rest alone (no vignette for "none")


def test_no_fault_is_identity():
    photo = torch.rand(2, 3, 32, 32)
    out = apply_local_fault(photo, torch.zeros(2, N_FAULT), _maps().expand(2, -1, -1, -1))
    assert torch.equal(out, photo)


def test_sky_fault_brightens_sky():
    photo = torch.full((1, 3, 32, 32), 0.4)
    p = torch.zeros(1, N_FAULT)
    p[0, 0] = 0.6  # +0.6 EV in linear light: sRGB 0.4 -> 0.48
    out = apply_local_fault(photo, p, _maps())
    assert out[0, :, :6].mean() > 0.46 and (out[0, :, 20:].mean() - 0.4).abs() < 0.01


def test_random_local_fault_shape_and_probability():
    rng = random.Random(0)
    faults = torch.stack([random_local_fault(rng, p=0.6) for _ in range(500)])
    assert faults.shape == (500, N_FAULT)
    active = (faults[:, :4].abs().sum(1) > 0).float().mean()
    assert 0.3 < active < 0.65


def test_masks_handle_depth_overshoot():
    m = _maps(depth=1.02)  # antialiased resize can overshoot 1
    masks = region_masks(m, torch.rand(1, 3, 32, 32))
    assert all(torch.isfinite(v).all() for v in masks.values())


def test_skin_finish_pulls_a_green_face_back_and_keeps_bw_gray():
    from grademl.color import rgb_to_lab
    from grademl.local_looks import skin_finish
    photo = torch.tensor([0.80, 0.62, 0.52]).view(1, 3, 1, 1).expand(1, 3, 4, 4).contiguous()  # skin
    green = torch.tensor([0.62, 0.70, 0.50]).view(1, 3, 1, 1).expand(1, 3, 4, 4).contiguous()  # graded green
    out = skin_finish(green, photo, torch.tensor([0.25]), torch.tensor([0.0]))

    def hue(x):
        lab = rgb_to_lab(x[0, :, 0, 0])
        return torch.rad2deg(torch.atan2(lab[2], lab[1])).item()
    assert abs(hue(out) - hue(photo)) < abs(hue(green) - hue(photo)) / 2 + 1
    gray = torch.full((1, 3, 4, 4), 0.5)
    out = skin_finish(gray, photo, torch.tensor([0.25]), torch.tensor([1.0]))
    assert (out[0, 0] - out[0, 1]).abs().max() < 0.01  # B&W stays gray, only lighter
    assert out.mean() > 0.5


def test_subject_cast_only_on_the_person():
    m = torch.zeros(1, 6, 32, 32)
    m[:, 1, 8:24, 8:24] = 1.0
    photo = torch.full((1, 3, 32, 32), 0.5)
    p = torch.zeros(1, N_FAULT)
    p[0, 6:8] = torch.tensor([-9.0, 4.0])  # green bounce
    out = apply_local_fault(photo, p, m)
    assert out[0, 1, 16, 16] > out[0, 0, 16, 16] + 0.02       # person: green
    assert (out[0, :, 0, 0] - 0.5).abs().max() < 0.01           # background untouched


def test_person_crop_contains_the_person():
    from grademl.local_looks import LocalGradePairs
    ds = LocalGradePairs.__new__(LocalGradePairs)
    maps = torch.zeros(6, 300, 400)
    maps[1, 100:200, 250:300] = 1.0
    t, l, h, w = ds._person_box(maps, random.Random(0))
    assert t <= 100 and t + h >= 200 and l <= 250 and l + w >= 300
    assert 0.74 <= h / w <= 1.34


def _sky_photo() -> torch.Tensor:
    # Bright sky over darker ground, so the mask refinement snaps to the horizon as on a photo.
    photo = torch.full((1, 3, 32, 32), 0.3)
    photo[..., :8, :] = 0.85
    return photo


def test_haze_needs_real_distance():
    # Depth is relative per photo, so "far" alone would haze the back of a room:
    # haze needs the farthest band of a ground with real depth spread, sky in the
    # frame and no close-up person.
    photo = _sky_photo()
    land = _maps(sky_rows=8)
    land[:, 5, 8:] = torch.linspace(0.0, 1.0, 24)[:, None]                    # far at the horizon, near below
    far = region_masks(land, photo)["far"][0, 0]
    assert far[9:11].mean() > 0.8 and far[24:].max() < 1e-6                   # distant hills hazed, foreground not
    flat = _maps(sky_rows=8, depth=0.5)
    assert region_masks(flat, photo)["far"].max() < 1e-6                      # no depth spread
    indoor = land.clone()
    indoor[:, 0] = 0
    assert region_masks(indoor, photo)["far"].max() < 1e-6                    # no sky: indoors
    portrait = land.clone()
    portrait[:, 1, 10:, 4:28] = 1.0                                           # a person fills the frame
    assert region_masks(portrait, photo)["far"].max() < 1e-6


def test_haze_has_no_rim_at_the_horizon():
    # The depth map is blurred across the sky edge: ground just under the horizon reads
    # farther than the hills behind it. It must get the same haze as the hills, not a band.
    photo = _sky_photo()
    land = _maps(sky_rows=8)
    land[:, 5, :8] = 0.0
    land[:, 5, 8:] = torch.linspace(0.2, 1.0, 24)[:, None]
    land[:, 5, 8:10] = 0.05                                                   # sky-blurred depth at the edge
    far = region_masks(land, photo)["far"][0, 0]
    assert far[8:10].mean() - far[10:12].mean() < 0.1
