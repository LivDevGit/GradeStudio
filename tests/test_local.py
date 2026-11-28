import torch

from grademl.local import LocalGradeNet, _pairs, apply_local, blend_weights, halo, random_shifts, slice_grid
from grademl.lut import identity_lut


def test_untrained_net_is_identity():
    net = LocalGradeNet(k=3, n_luts=8, lut_size=17, width=8, hidden=64, cond_dim=5).eval()
    img = torch.rand(2, 3, 256, 256)
    with torch.no_grad():
        luts, grid = net(img, torch.eye(5)[:2])
    assert luts.shape == (2, 3, 3, 17, 17, 17) and grid.shape == (2, 3, 8, 16, 16)
    assert torch.allclose(luts, identity_lut(17).expand_as(luts), atol=1e-6)
    out = apply_local(torch.rand(2, 3, 100, 70), luts, grid)
    assert out.shape == (2, 3, 100, 70)


def test_grid_slices_by_luma():
    # Two luma bins: dark pixels -> LUT 0, bright pixels -> LUT 1, anywhere in the frame.
    grid = torch.zeros(1, 2, 2, 4, 4)
    grid[:, 0, 0], grid[:, 1, 1] = 10, 10
    img = torch.zeros(1, 3, 8, 8)
    img[..., :, 4:] = 1.0
    w = blend_weights(grid, img)
    assert w[0, 0, :, :4].min() > 0.99 and w[0, 1, :, 4:].min() > 0.99


def test_slice_is_resolution_independent():
    grid = torch.randn(1, 2, 4, 6, 6)
    img = torch.rand(1, 3, 64, 64)
    big = torch.nn.functional.interpolate(img, size=(128, 128), mode="nearest")
    a = slice_grid(grid, img)
    b = torch.nn.functional.interpolate(slice_grid(grid, big), size=(64, 64), mode="area")
    assert (a - b).abs().mean() < 0.05


def test_packed_grid_matches_slicing():
    # The app's packed-texture slicing (ios/LocalGrade.ci.metal) must equal slice_grid.
    from grademl.local import pack_grid, slice_packed
    torch.manual_seed(0)
    for k in (3, 4):
        grid = torch.randn(1, k, 8, 16, 16)
        img = torch.rand(1, 3, 37, 53)
        ref = blend_weights(grid, img)[0]
        got = slice_packed(pack_grid(grid[0]), img[0], 8)
        assert torch.allclose(got[:k], ref, atol=1e-4)
        assert k == 4 or got[k:].abs().max() < 1e-6


def test_match_net_shapes_identity_and_reference_dependence():
    from grademl.local import MatchLocalNet
    net = MatchLocalNet(k=3, n_luts=8, lut_size=17, width=8, hidden=64).eval()
    p, r = torch.rand(2, 3, 256, 256), torch.rand(2, 3, 256, 256)
    with torch.no_grad():
        luts, grid = net(p, r)
        assert luts.shape == (2, 3, 3, 17, 17, 17) and grid.shape == (2, 3, 8, 16, 16)
        assert torch.allclose(luts, identity_lut(17).expand_as(luts), atol=1e-6)
        net.luts.basis.normal_(std=0.05)
        a = net(p, r)[0]
        b = net(p, r.flip(1))[0]
    assert (a - b).abs().max() > 1e-4


def test_pairs_are_aligned():
    x = torch.arange(30.).view(1, 1, 5, 6)
    for dy, dx in [(2, 0), (0, -3), (-1, 2), (3, 3)]:
        a, b = _pairs(x, dy, dx)
        assert a.shape == b.shape
        assert torch.equal(b - a, torch.full_like(a, dy * 6 + dx))


def test_halo_flags_position_switches_not_edges():
    # A flat sky: graded alike everywhere -> no halo; graded differently on
    # the left half (a position switch, as around a tree) -> halo.
    sky = torch.full((1, 3, 64, 64), 0.7)
    assert float(halo(sky, sky * 0.9)) < 1e-6
    split = sky.clone()
    split[..., :32] *= 0.8
    assert float(halo(sky, split)) > 1e-3
    # The same switch along a real edge (different input colors) is fine,
    # and so is anything the target does too.
    edge = sky.clone()
    edge[..., :32] = 0.1
    assert float(halo(edge, edge * torch.where(torch.arange(64) < 32, 0.8, 1.0))) < 1e-6
    assert float(halo(sky, split, split)) < 1e-6
    assert all(2 <= (dy * dy + dx * dx) ** 0.5 <= 25 for dy, dx in random_shifts(16))


def test_scene_head_is_training_only():
    # The scene head adds an output only when asked; the default forward (used by the
    # Core ML export) is unchanged, and the head's weights are the only new keys.
    torch.manual_seed(0)
    plain = LocalGradeNet(k=3, n_luts=8, lut_size=17, width=8, hidden=64, cond_dim=5).eval()
    net = LocalGradeNet(k=3, n_luts=8, lut_size=17, width=8, hidden=64, cond_dim=5, scene_head=7).eval()
    missing, unexpected = net.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith("scene.") for k in missing)
    img, cond = torch.rand(2, 3, 256, 256), torch.eye(5)[:2]
    with torch.no_grad():
        a, b = plain(img, cond), net(img, cond)
        luts, grid, scene = net(img, cond, return_scene=True)
    assert len(b) == 2 and torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert torch.equal(luts, b[0]) and scene.shape == (2, 7, 16, 16)


def test_scene_targets():
    from grademl.local_looks import SCENE_CHANNELS, scene_targets
    maps = torch.rand(2, 6, 256, 256)
    t = scene_targets(maps, torch.rand(2, 3, 256, 256), 16)
    assert t.shape == (2, len(SCENE_CHANNELS), 16, 16) and t.min() >= 0 and t.max() <= 1
    assert torch.allclose(t[:, :6], torch.nn.functional.adaptive_avg_pool2d(maps, 16))


def test_mbv3_backbone_shapes_identity_and_init_from_conv_model():
    # The pretrained-backbone variant keeps every head's shape, so a conv-stem
    # model's heads load into it; untrained, it still leaves the photo unchanged.
    torch.manual_seed(0)
    conv = LocalGradeNet(k=3, n_luts=8, lut_size=17, width=8, hidden=64, cond_dim=5, scene_head=7)
    net = LocalGradeNet(k=3, n_luts=8, lut_size=17, width=8, hidden=64, cond_dim=5, scene_head=7,
                        backbone="mbv3l").eval()
    missing, unexpected = net.load_state_dict(conv.state_dict(), strict=False)
    assert all(k.startswith(("features.", "proj.", "pool_proj.", "mean", "std")) for k in missing)
    assert unexpected and all(k.startswith(("stem.", "down.")) for k in unexpected)
    with torch.no_grad():
        luts, grid, scene = net(torch.rand(2, 3, 256, 256), torch.eye(5)[:2], return_scene=True)
    assert luts.shape == (2, 3, 3, 17, 17, 17) and grid.shape == (2, 3, 8, 16, 16) and scene.shape == (2, 7, 16, 16)
    assert torch.allclose(luts, identity_lut(17).expand_as(luts), atol=1e-6)


def test_split_shared_and_head_match_the_full_model():
    # The app can run shared() once per photo and head() once per style: one photo
    # broadcast against S styles must equal S full forward passes.
    from grademl.local import LocalGradeNet
    torch.manual_seed(0)
    for backbone in ("conv", "mbv3l"):
        net = LocalGradeNet(k=3, n_luts=8, lut_size=17, width=8, hidden=64, cond_dim=5,
                            backbone=backbone).eval()
        with torch.no_grad():
            net.luts.basis.normal_(std=0.05)
            net.grid_head[-1].weight.normal_(std=0.05)
            img, styles = torch.rand(1, 3, 256, 256), torch.eye(5)
            # One style at a time: batched convs sum in another order (~1e-4 apart in fp32).
            runs = [net(img, styles[i:i + 1]) for i in range(5)]
            full = torch.cat([r[0] for r in runs]), torch.cat([r[1] for r in runs])
            feat, glob = net.shared(img)
            split = net.head(feat, glob, styles)
            flat = net.head(feat, glob, styles, flat=True)
        assert feat.shape[0] == 1 and split[0].shape == full[0].shape and split[1].shape == full[1].shape
        assert torch.allclose(split[0], full[0], atol=1e-5) and torch.allclose(split[1], full[1], atol=1e-5)
        assert torch.allclose(flat[0], full[0].flatten(0, 1), atol=1e-5)


def test_match_net_mbv3_backbone_loads_conv_heads():
    # MatchNet-L with the pretrained encoder keeps every head's shape: a conv-stem
    # MatchNet-L's attention, MLP and heads load into it.
    from grademl.local import BACKBONE_NEW, BACKBONE_OLD, MatchLocalNet
    conv = MatchLocalNet(k=3, n_luts=8, lut_size=17, width=8, hidden=64)
    net = MatchLocalNet(k=3, n_luts=8, lut_size=17, width=8, hidden=64, backbone="mbv3l").eval()
    missing, unexpected = net.load_state_dict(conv.state_dict(), strict=False)
    assert missing and all(k.startswith(BACKBONE_NEW) for k in missing)
    assert unexpected and all(k.startswith(BACKBONE_OLD) for k in unexpected)
    with torch.no_grad():
        luts, grid = net(torch.rand(2, 3, 256, 256), torch.rand(2, 3, 256, 256))
    assert luts.shape == (2, 3, 3, 17, 17, 17) and grid.shape == (2, 3, 8, 16, 16)
