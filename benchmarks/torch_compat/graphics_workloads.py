"""3D Gaussian Splatting, 3DGS variants, and CV/CG neural graphics workloads.

Every workload is self-contained (pure PyTorch / Jittor-compat APIs, zero external
C++ extension dependencies), deterministic, and supports both eager execution and
``torch.compile(mode="reduce-overhead")`` / CUDA-graph replay.
"""

import math

import numpy as np

try:
    from .workload_defs.base import Workload
except ImportError:
    from workload_defs.base import Workload


# --------------------------------------------------------------------------
# Shared differentiable rendering & 3D geometry primitives
# --------------------------------------------------------------------------

def _quat_to_rotmat(torch, quats):
    """Convert normalized (..., 4) (w, x, y, z) quaternions to (..., 3, 3) rotation matrices."""
    q = quats / quats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    w, x, y, z = q.unbind(dim=-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    row0 = torch.stack((r00, r01, r02), dim=-1)
    row1 = torch.stack((r10, r11, r12), dim=-1)
    row2 = torch.stack((r20, r21, r22), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def _eval_sh_deg3(torch, sh_coeffs, dirs):
    """Evaluate degree-3 spherical harmonics: sh_coeffs (N, 16, 3), dirs (N, 3) -> RGB (N, 3)."""
    d = dirs / dirs.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    xx, yy, zz = x * x, y * y, z * z
    xy, yz, xz = x * y, y * z, x * z

    c0 = 0.28209479177387814
    c1 = 0.4886025119029199
    c2_0 = 1.0925484305920792
    c2_1 = -1.0925484305920792
    c2_2 = 0.31539156525252005
    c2_3 = -1.0925484305920792
    c2_4 = 0.5462742152960396
    c3_0 = -0.5900435899266435
    c3_1 = 2.890611442640554
    c3_2 = -0.4570457994644658
    c3_3 = 0.3731763325901154
    c3_4 = -0.4570457994644658
    c3_5 = 1.445305721320277
    c3_6 = -0.5900435899266435

    ones = torch.ones_like(x)
    basis = torch.stack((
        c0 * ones,
        -c1 * y,
        c1 * z,
        -c1 * x,
        c2_0 * xy,
        c2_1 * yz,
        c2_2 * (2.0 * zz - xx - yy),
        c2_3 * xz,
        c2_4 * (xx - yy),
        c3_0 * y * (3.0 * xx - yy),
        c3_1 * xy * z,
        c3_2 * y * (4.0 * zz - xx - yy),
        c3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
        c3_4 * x * (4.0 * zz - xx - yy),
        c3_5 * z * (xx - yy),
        c3_6 * x * (xx - 3.0 * yy),
    ), dim=-1)  # (N, 16)
    rgb = (basis.unsqueeze(-1) * sh_coeffs).sum(dim=1) + 0.5
    return rgb.clamp(0.0, 1.0)


def _ssim_loss_5x5(torch, pred, target, kernel):
    """Differentiable 1 - SSIM using a fixed 5x5 depthwise Gaussian kernel on (1, 3, H, W)."""
    F = torch.nn.functional
    mu_x = F.conv2d(pred, kernel, padding=2, groups=3)
    mu_y = F.conv2d(target, kernel, padding=2, groups=3)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sig_x2 = (F.conv2d(pred * pred, kernel, padding=2, groups=3) - mu_x2).clamp(min=0.0)
    sig_y2 = (F.conv2d(target * target, kernel, padding=2, groups=3) - mu_y2).clamp(min=0.0)
    sig_xy = F.conv2d(pred * target, kernel, padding=2, groups=3) - mu_xy
    c1 = 0.01 * 0.01
    c2 = 0.03 * 0.03
    ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2) + 1e-6
    )
    return 1.0 - ssim_map.mean()


def _make_gaussian_kernel_5x5(torch, device, dtype):
    coords = np.arange(-2, 3, dtype=np.float32)
    g1d = np.exp(-0.5 * (coords / 1.5) ** 2)
    g2d = np.outer(g1d, g1d)
    g2d = (g2d / g2d.sum()).astype(np.float32)
    k = np.broadcast_to(g2d[None, None, :, :], (3, 1, 5, 5)).copy()
    return torch.tensor(k, device=device, dtype=dtype)


def _make_tile_grid(tiles_per_side, tile_size):
    """Return pixel coordinates (T, P, 2) for a square image of (tiles_per_side * tile_size)^2."""
    coords = []
    for ty in range(tiles_per_side):
        for tx in range(tiles_per_side):
            ys = np.arange(ty * tile_size, (ty + 1) * tile_size, dtype=np.float32) + 0.5
            xs = np.arange(tx * tile_size, (tx + 1) * tile_size, dtype=np.float32) + 0.5
            yy, xx = np.meshgrid(ys, xs, indexing="ij")
            coords.append(np.stack((xx.reshape(-1), yy.reshape(-1)), axis=-1))
    return np.stack(coords, axis=0)  # (T, P, 2)


def _tiles_to_image(rgb_tp, tiles_per_side, tile_size):
    """Reshape (T, P, 3) tile pixels into (1, 3, H, W) image tensor."""
    h = tiles_per_side * tile_size
    x = rgb_tp.reshape(tiles_per_side, tiles_per_side, tile_size, tile_size, 3)
    x = x.permute(0, 2, 1, 3, 4).reshape(1, h, h, 3)
    return x.permute(0, 3, 1, 2).contiguous()


def _ewasplat_3dgs(torch, means3d, log_scales, quats, opacity_logit, rgb,
                   view_rot, view_trans, tile_ids, pixel_xy, focal, cx, cy):
    """Differentiable 3DGS EWA projection + tile-batched front-to-back alpha compositing.

    Inputs:
        means3d: (N, 3), log_scales: (N, 3), quats: (N, 4), opacity_logit: (N, 1), rgb: (N, 3)
        view_rot: (3, 3), view_trans: (3,)
        tile_ids: (T, K) depth-sorted Gaussian indices per tile
        pixel_xy: (T, P, 2) pixel coordinates per tile
    Returns:
        rgb_tp: (T, P, 3), depth_tp: (T, P, 1)
    """
    # 1. Transform means into camera coordinates
    cam_pts = means3d @ view_rot.transpose(0, 1) + view_trans.unsqueeze(0)  # (N, 3)
    z = cam_pts[:, 2].clamp(min=0.5)
    inv_z = 1.0 / z
    inv_z2 = inv_z * inv_z
    means2d_x = focal * cam_pts[:, 0] * inv_z + cx
    means2d_y = focal * cam_pts[:, 1] * inv_z + cy
    means2d = torch.stack((means2d_x, means2d_y), dim=-1)  # (N, 2)

    # 2. 3D covariance Sigma = R S S^T R^T and EWA 2D projection cov2d = J W Sigma W^T J^T
    rot = _quat_to_rotmat(torch, quats)  # (N, 3, 3)
    scales = torch.exp(log_scales.clamp(-6.0, 1.5))  # (N, 3)
    rs = rot * scales.unsqueeze(-2)  # (N, 3, 3)
    cov3d = torch.bmm(rs, rs.transpose(-1, -2))  # (N, 3, 3)

    # Jacobian of perspective projection J (N, 2, 3)
    zeros = torch.zeros_like(z)
    tx = cam_pts[:, 0].clamp(-3.0 * z, 3.0 * z)
    ty = cam_pts[:, 1].clamp(-3.0 * z, 3.0 * z)
    j0 = torch.stack((focal * inv_z, zeros, -focal * tx * inv_z2), dim=-1)
    j1 = torch.stack((zeros, focal * inv_z, -focal * ty * inv_z2), dim=-1)
    jac = torch.stack((j0, j1), dim=-2)  # (N, 2, 3)

    jw = torch.matmul(jac, view_rot.unsqueeze(0))  # (N, 2, 3)
    cov2d = torch.bmm(torch.bmm(jw, cov3d), jw.transpose(-1, -2))  # (N, 2, 2)

    # Anti-aliasing low-pass filter + analytic 2x2 conic inverse
    a = cov2d[:, 0, 0] + 0.3
    b = cov2d[:, 0, 1]
    c = cov2d[:, 1, 1] + 0.3
    det = (a * c - b * b).clamp(min=1e-4)
    inv_det = 1.0 / det
    conic = torch.stack((c * inv_det, -b * inv_det, a * inv_det), dim=-1)  # (N, 3)
    opacities = torch.sigmoid(opacity_logit).squeeze(-1)  # (N,)

    # 3. Gather per-tile depth-sorted Gaussians (T, K, ...)
    T, K = tile_ids.shape
    flat_ids = tile_ids.reshape(-1)
    m2d_tk = means2d.index_select(0, flat_ids).reshape(T, K, 2)
    conic_tk = conic.index_select(0, flat_ids).reshape(T, K, 3)
    opa_tk = opacities.index_select(0, flat_ids).reshape(T, K)
    rgb_tk = rgb.index_select(0, flat_ids).reshape(T, K, 3)
    z_tk = z.index_select(0, flat_ids).reshape(T, K)

    # 4. Evaluate 2D Gaussian splats over (T, K, P)
    dx = pixel_xy[:, None, :, 0] - m2d_tk[:, :, None, 0]  # (T, K, P)
    dy = pixel_xy[:, None, :, 1] - m2d_tk[:, :, None, 1]  # (T, K, P)
    power = -0.5 * (
        conic_tk[:, :, None, 0] * dx * dx
        + 2.0 * conic_tk[:, :, None, 1] * dx * dy
        + conic_tk[:, :, None, 2] * dy * dy
    )
    weight = torch.exp(power.clamp(min=-20.0, max=0.0))
    alpha = (opa_tk[:, :, None] * weight).clamp(0.0, 0.99)  # (T, K, P)

    # 5. Front-to-back transmittance T_k = prod_{j<k} (1 - alpha_j)
    one_minus = (1.0 - alpha).clamp(min=1e-4)
    trans_full = torch.cumprod(one_minus, dim=1)
    ones = torch.ones((T, 1, pixel_xy.shape[1]), device=alpha.device, dtype=alpha.dtype)
    trans = torch.cat((ones, trans_full[:, :-1, :]), dim=1)
    contrib = trans * alpha  # (T, K, P)

    # 6. Composite RGB and expected depth via batched matmul: (T, P, K) @ (T, K, 3)
    contrib_tpk = contrib.transpose(1, 2)  # (T, P, K)
    rgb_tp = torch.bmm(contrib_tpk, rgb_tk)  # (T, P, 3)
    depth_tp = torch.bmm(contrib_tpk, z_tk.unsqueeze(-1))  # (T, P, 1)
    return rgb_tp, depth_tp


# --------------------------------------------------------------------------
# 1 & 2. 3D Gaussian Splatting (Kerbl et al., SIGGRAPH 2023)
# --------------------------------------------------------------------------

class _GaussianSplatting3D(Workload):
    family = "graphics"
    default_dtype = "float32"
    compile_what = "run"
    stochastic = False
    iterations = (3, 10)

    def _build_scene(self, train=False):
        torch = self.torch
        nn = torch.nn
        self.num_gaussians = 1024 if self.tiny else 16384
        self.tiles_per_side = 2 if self.tiny else 8
        self.tile_size = 8 if self.tiny else 16
        self.k_per_tile = 16 if self.tiny else 64
        self.img_size = self.tiles_per_side * self.tile_size
        self.focal = float(self.img_size) * 0.9
        self.cx = float(self.img_size) * 0.5
        self.cy = float(self.img_size) * 0.5
        self.num_tiles = self.tiles_per_side * self.tiles_per_side
        self.pixels_per_tile = self.tile_size * self.tile_size

        class Scene3DGS(nn.Module):
            def __init__(mod, n, rng, device, dtype):
                super().__init__()
                pts = rng.uniform(-1.2, 1.2, (n, 3)).astype(np.float32)
                pts[:, 2] += 3.0
                mod.means3d = nn.Parameter(torch.tensor(pts, device=device, dtype=dtype))
                mod.log_scales = nn.Parameter(torch.tensor(
                    rng.uniform(-3.5, -2.0, (n, 3)).astype(np.float32), device=device, dtype=dtype))
                quats = rng.standard_normal((n, 4)).astype(np.float32)
                quats /= np.linalg.norm(quats, axis=-1, keepdims=True) + 1e-6
                mod.quats = nn.Parameter(torch.tensor(quats, device=device, dtype=dtype))
                mod.opacity_logit = nn.Parameter(torch.tensor(
                    rng.uniform(-1.0, 1.0, (n, 1)).astype(np.float32), device=device, dtype=dtype))
                mod.sh_coeffs = nn.Parameter(torch.tensor(
                    rng.normal(0.0, 0.2, (n, 16, 3)).astype(np.float32), device=device, dtype=dtype))

            def forward(mod, view_rot, view_trans, cam_pos, tile_ids, pixel_xy, focal, cx, cy):
                dirs = mod.means3d - cam_pos.unsqueeze(0)
                rgb = _eval_sh_deg3(torch, mod.sh_coeffs, dirs)
                return _ewasplat_3dgs(
                    torch, mod.means3d, mod.log_scales, mod.quats, mod.opacity_logit,
                    rgb, view_rot, view_trans, tile_ids, pixel_xy, focal, cx, cy,
                )

        self.model = Scene3DGS(self.num_gaussians, self.rng, self.device, self.dtype)
        self.model.train() if train else self.model.eval()
        self.pixel_xy = torch.tensor(
            _make_tile_grid(self.tiles_per_side, self.tile_size),
            device=self.device, dtype=self.dtype,
        )
        self.ssim_kernel = _make_gaussian_kernel_5x5(torch, self.device, self.dtype)

        self.pool = []
        for i in range(self.pool_size):
            ang = 0.15 * (i - 1.5)
            c, s = math.cos(ang), math.sin(ang)
            vrot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
            vtrans = np.array([0.05 * i, -0.03 * i, 0.2], dtype=np.float32)
            cpos = (-vrot.T @ vtrans).astype(np.float32)
            tids = self.rng.integers(0, self.num_gaussians, (self.num_tiles, self.k_per_tile)).astype(np.int64)
            target = self.rng.uniform(0.0, 1.0, (1, 3, self.img_size, self.img_size)).astype(np.float32)
            item = (
                torch.tensor(vrot, device=self.device, dtype=self.dtype),
                torch.tensor(vtrans, device=self.device, dtype=self.dtype),
                torch.tensor(cpos, device=self.device, dtype=self.dtype),
                torch.tensor(tids, device=self.device),
            )
            if train:
                item = item + (torch.tensor(target, device=self.device, dtype=self.dtype),)
            self.pool.append(item)
        self.items = self.img_size * self.img_size

    def config(self):
        return {
            "gaussians": self.num_gaussians,
            "resolution": f"{self.img_size}x{self.img_size}",
            "tiles": self.num_tiles,
            "k_per_tile": self.k_per_tile,
        }


class ThreeDGSInfer(_GaussianSplatting3D):
    name = "3dgs_infer"
    mode = "infer"
    unit = "pixels/s"
    description = "3D Gaussian Splatting differentiable EWA projection, deg-3 SH, and tile alpha compositing (16K Gaussians, 128x128)"

    def setup(self):
        self._build_scene(train=False)

    def run(self, view_rot, view_trans, cam_pos, tile_ids):
        with self.torch.no_grad():
            rgb_tp, depth_tp = self.model(
                view_rot, view_trans, cam_pos, tile_ids,
                self.pixel_xy, self.focal, self.cx, self.cy,
            )
        return [rgb_tp, depth_tp]


class ThreeDGSTrain(_GaussianSplatting3D):
    name = "3dgs_train"
    mode = "train"
    unit = "pixels/s"
    description = "3D Gaussian Splatting training step: EWA projection, deg-3 SH, tile compositing, L1+SSIM loss, AdamW"

    def setup(self):
        self._build_scene(train=True)
        self.optimizer = self.torch.optim.AdamW(self.model.parameters(), lr=1e-3)

    def run(self, view_rot, view_trans, cam_pos, tile_ids, target_rgb):
        torch = self.torch
        F = torch.nn.functional
        rgb_tp, _ = self.model(
            view_rot, view_trans, cam_pos, tile_ids,
            self.pixel_xy, self.focal, self.cx, self.cy,
        )
        rgb_img = _tiles_to_image(rgb_tp, self.tiles_per_side, self.tile_size)
        l1 = F.l1_loss(rgb_img, target_rgb)
        ssim = _ssim_loss_5x5(self.torch, rgb_img, target_rgb, self.ssim_kernel)
        loss = 0.8 * l1 + 0.2 * ssim
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return [loss]


# --------------------------------------------------------------------------
# 3 & 4. 2D Gaussian Splatting (Huang et al., SIGGRAPH 2024)
# --------------------------------------------------------------------------

class _GaussianSplatting2D(Workload):
    family = "graphics"
    default_dtype = "float32"
    compile_what = "run"
    stochastic = False
    iterations = (3, 10)

    def _build_scene(self, train=False):
        torch = self.torch
        nn = torch.nn
        self.num_surfels = 1024 if self.tiny else 16384
        self.tiles_per_side = 2 if self.tiny else 8
        self.tile_size = 8 if self.tiny else 16
        self.k_per_tile = 16 if self.tiny else 48
        self.img_size = self.tiles_per_side * self.tile_size
        self.focal = float(self.img_size) * 0.9
        self.cx = float(self.img_size) * 0.5
        self.cy = float(self.img_size) * 0.5
        self.num_tiles = self.tiles_per_side * self.tiles_per_side

        class Scene2DGS(nn.Module):
            def __init__(mod, n, rng, device, dtype):
                super().__init__()
                pts = rng.uniform(-1.2, 1.2, (n, 3)).astype(np.float32)
                pts[:, 2] += 3.0
                mod.means3d = nn.Parameter(torch.tensor(pts, device=device, dtype=dtype))
                mod.log_scales2d = nn.Parameter(torch.tensor(
                    rng.uniform(-3.0, -1.5, (n, 2)).astype(np.float32), device=device, dtype=dtype))
                quats = rng.standard_normal((n, 4)).astype(np.float32)
                quats /= np.linalg.norm(quats, axis=-1, keepdims=True) + 1e-6
                mod.quats = nn.Parameter(torch.tensor(quats, device=device, dtype=dtype))
                mod.opacity_logit = nn.Parameter(torch.tensor(
                    rng.uniform(-1.0, 1.0, (n, 1)).astype(np.float32), device=device, dtype=dtype))
                mod.sh_coeffs = nn.Parameter(torch.tensor(
                    rng.normal(0.0, 0.2, (n, 16, 3)).astype(np.float32), device=device, dtype=dtype))

            def forward(mod, view_rot, view_trans, cam_pos, tile_ids, ray_dirs):
                # Oriented 2D surfels: tangent basis (t_u, t_v) and normal n in camera space
                rot = _quat_to_rotmat(torch, mod.quats)  # (N, 3, 3)
                rot_cam = torch.matmul(view_rot.unsqueeze(0), rot)  # (N, 3, 3)
                tu = rot_cam[:, :, 0]  # (N, 3)
                tv = rot_cam[:, :, 1]  # (N, 3)
                normal = rot_cam[:, :, 2]  # (N, 3)
                p0 = mod.means3d @ view_rot.transpose(0, 1) + view_trans.unsqueeze(0)  # (N, 3)
                p0_dot_n = (p0 * normal).sum(dim=-1)  # (N,)
                inv_scales = torch.exp((-mod.log_scales2d).clamp(-2.0, 4.0))  # (N, 2)
                tu_s = tu * inv_scales[:, 0:1]
                tv_s = tv * inv_scales[:, 1:2]
                opacities = torch.sigmoid(mod.opacity_logit).squeeze(-1)
                rgb = _eval_sh_deg3(torch, mod.sh_coeffs, mod.means3d - cam_pos.unsqueeze(0))

                # Gather per-tile surfels (T, K, ...)
                T, K = tile_ids.shape
                flat = tile_ids.reshape(-1)
                p0_tk = p0.index_select(0, flat).reshape(T, K, 3)
                p0n_tk = p0_dot_n.index_select(0, flat).reshape(T, K)
                n_tk = normal.index_select(0, flat).reshape(T, K, 3)
                tus_tk = tu_s.index_select(0, flat).reshape(T, K, 3)
                tvs_tk = tv_s.index_select(0, flat).reshape(T, K, 3)
                opa_tk = opacities.index_select(0, flat).reshape(T, K)
                rgb_tk = rgb.index_select(0, flat).reshape(T, K, 3)

                # Exact ray-surfel plane intersection via batched matmul:
                # ray_dirs: (T, P, 3) -> dot with n, tu_s, tv_s -> (T, K, P)
                rays_t = ray_dirs.transpose(1, 2)  # (T, 3, P)
                denom = torch.bmm(n_tk, rays_t)  # (T, K, P)
                safe_denom = torch.where(denom >= 0.0, denom.clamp(min=0.05), denom.clamp(max=-0.05))
                t_hit = (p0n_tk.unsqueeze(-1) / safe_denom).clamp(0.2, 15.0)  # (T, K, P)

                # Local surfel (u, v) = ((t_hit * ray - p0) . tu_s, (t_hit * ray - p0) . tv_s)
                r_dot_tu = torch.bmm(tus_tk, rays_t)  # (T, K, P)
                r_dot_tv = torch.bmm(tvs_tk, rays_t)  # (T, K, P)
                p0_dot_tu = (p0_tk * tus_tk).sum(dim=-1, keepdim=True)  # (T, K, 1)
                p0_dot_tv = (p0_tk * tvs_tk).sum(dim=-1, keepdim=True)  # (T, K, 1)
                u = t_hit * r_dot_tu - p0_dot_tu
                v = t_hit * r_dot_tv - p0_dot_tv

                # 2D Gaussian weight in surfel local coordinates
                power = -0.5 * (u * u + v * v)
                alpha = (opa_tk.unsqueeze(-1) * torch.exp(power.clamp(min=-20.0, max=0.0))).clamp(0.0, 0.99)

                one_minus = (1.0 - alpha).clamp(min=1e-4)
                trans_full = torch.cumprod(one_minus, dim=1)
                ones = torch.ones((T, 1, ray_dirs.shape[1]), device=alpha.device, dtype=alpha.dtype)
                trans = torch.cat((ones, trans_full[:, :-1, :]), dim=1)
                contrib = trans * alpha  # (T, K, P)

                contrib_tpk = contrib.transpose(1, 2)
                rgb_tp = torch.bmm(contrib_tpk, rgb_tk)  # (T, P, 3)
                normal_tp = torch.bmm(contrib_tpk, n_tk)  # (T, P, 3)
                depth_tp = (contrib * t_hit).sum(dim=1, keepdim=False).unsqueeze(-1)  # (T, P, 1)
                return rgb_tp, normal_tp, depth_tp

        self.model = Scene2DGS(self.num_surfels, self.rng, self.device, self.dtype)
        self.model.train() if train else self.model.eval()

        # Precompute normalized camera ray directions (T, P, 3)
        pxy = _make_tile_grid(self.tiles_per_side, self.tile_size)
        rx = (pxy[..., 0] - self.cx) / self.focal
        ry = (pxy[..., 1] - self.cy) / self.focal
        rz = np.ones_like(rx)
        rays = np.stack((rx, ry, rz), axis=-1)
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True) + 1e-6
        self.ray_dirs = torch.tensor(rays.astype(np.float32), device=self.device, dtype=self.dtype)
        self.ssim_kernel = _make_gaussian_kernel_5x5(torch, self.device, self.dtype)

        self.pool = []
        for i in range(self.pool_size):
            ang = 0.15 * (i - 1.5)
            c, s = math.cos(ang), math.sin(ang)
            vrot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
            vtrans = np.array([0.05 * i, -0.03 * i, 0.2], dtype=np.float32)
            cpos = (-vrot.T @ vtrans).astype(np.float32)
            tids = self.rng.integers(0, self.num_surfels, (self.num_tiles, self.k_per_tile)).astype(np.int64)
            target = self.rng.uniform(0.0, 1.0, (1, 3, self.img_size, self.img_size)).astype(np.float32)
            item = (
                torch.tensor(vrot, device=self.device, dtype=self.dtype),
                torch.tensor(vtrans, device=self.device, dtype=self.dtype),
                torch.tensor(cpos, device=self.device, dtype=self.dtype),
                torch.tensor(tids, device=self.device),
            )
            if train:
                item = item + (torch.tensor(target, device=self.device, dtype=self.dtype),)
            self.pool.append(item)
        self.items = self.img_size * self.img_size

    def config(self):
        return {
            "surfels": self.num_surfels,
            "resolution": f"{self.img_size}x{self.img_size}",
            "tiles": self.num_tiles,
            "k_per_tile": self.k_per_tile,
        }


class TwoDGSInfer(_GaussianSplatting2D):
    name = "2dgs_infer"
    mode = "infer"
    unit = "pixels/s"
    description = "2D Gaussian Splatting oriented planar surfels with exact ray-splat intersection, normal & depth compositing"

    def setup(self):
        self._build_scene(train=False)

    def run(self, view_rot, view_trans, cam_pos, tile_ids):
        with self.torch.no_grad():
            rgb_tp, normal_tp, depth_tp = self.model(
                view_rot, view_trans, cam_pos, tile_ids, self.ray_dirs,
            )
        return [rgb_tp, normal_tp, depth_tp]


class TwoDGSTrain(_GaussianSplatting2D):
    name = "2dgs_train"
    mode = "train"
    unit = "pixels/s"
    description = "2D Gaussian Splatting training step: ray-surfel intersection, L1+SSIM + normal/depth consistency, AdamW"

    def setup(self):
        self._build_scene(train=True)
        self.optimizer = self.torch.optim.AdamW(self.model.parameters(), lr=1e-3)

    def run(self, view_rot, view_trans, cam_pos, tile_ids, target_rgb):
        torch = self.torch
        F = torch.nn.functional
        rgb_tp, normal_tp, depth_tp = self.model(
            view_rot, view_trans, cam_pos, tile_ids, self.ray_dirs,
        )
        rgb_img = _tiles_to_image(rgb_tp, self.tiles_per_side, self.tile_size)
        l1 = F.l1_loss(rgb_img, target_rgb)
        ssim = _ssim_loss_5x5(self.torch, rgb_img, target_rgb, self.ssim_kernel)
        # Normal smoothness & depth variance regularization
        normal_reg = (1.0 - (normal_tp * normal_tp).sum(dim=-1).clamp(max=1.0)).mean()
        depth_tv = (depth_tp[:, 1:, :] - depth_tp[:, :-1, :]).abs().mean()
        loss = 0.8 * l1 + 0.2 * ssim + 0.05 * normal_reg + 0.01 * depth_tv
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return [loss]


# --------------------------------------------------------------------------
# 5 & 6. 4D Gaussian Splatting / HexPlane Deformable 3DGS (Wu et al., CVPR 2024)
# --------------------------------------------------------------------------

class _GaussianSplatting4D(Workload):
    family = "graphics"
    default_dtype = "float32"
    compile_what = "run"
    stochastic = False
    iterations = (3, 10)

    def _build_scene(self, train=False):
        torch = self.torch
        nn = torch.nn
        F = nn.functional
        self.num_gaussians = 1024 if self.tiny else 16384
        self.tiles_per_side = 2 if self.tiny else 8
        self.tile_size = 8 if self.tiny else 16
        self.k_per_tile = 16 if self.tiny else 48
        self.img_size = self.tiles_per_side * self.tile_size
        self.focal = float(self.img_size) * 0.9
        self.cx = float(self.img_size) * 0.5
        self.cy = float(self.img_size) * 0.5
        self.num_tiles = self.tiles_per_side * self.tiles_per_side
        self.plane_res = 16 if self.tiny else 32
        self.plane_ch = 16

        class Scene4DGS(nn.Module):
            def __init__(mod, n, plane_res, plane_ch, rng, device, dtype):
                super().__init__()
                pts = rng.uniform(-1.0, 1.0, (n, 3)).astype(np.float32)
                pts[:, 2] += 3.0
                mod.means3d = nn.Parameter(torch.tensor(pts, device=device, dtype=dtype))
                mod.log_scales = nn.Parameter(torch.tensor(
                    rng.uniform(-3.5, -2.0, (n, 3)).astype(np.float32), device=device, dtype=dtype))
                quats = rng.standard_normal((n, 4)).astype(np.float32)
                quats /= np.linalg.norm(quats, axis=-1, keepdims=True) + 1e-6
                mod.quats = nn.Parameter(torch.tensor(quats, device=device, dtype=dtype))
                mod.opacity_logit = nn.Parameter(torch.tensor(
                    rng.uniform(-1.0, 1.0, (n, 1)).astype(np.float32), device=device, dtype=dtype))
                mod.sh_coeffs = nn.Parameter(torch.tensor(
                    rng.normal(0.0, 0.2, (n, 16, 3)).astype(np.float32), device=device, dtype=dtype))
                # HexPlane 6 spatiotemporal planes: (xy, xz, yz, xt, yt, zt)
                mod.planes = nn.Parameter(torch.tensor(
                    rng.normal(0.0, 0.1, (6, plane_ch, plane_res, plane_res)).astype(np.float32),
                    device=device, dtype=dtype,
                ))
                mod.deform_net = nn.Sequential(
                    nn.Linear(plane_ch * 6, 64),
                    nn.ReLU(),
                    nn.Linear(64, 64),
                    nn.ReLU(),
                    nn.Linear(64, 10),  # d_xyz(3), d_scale(3), d_quat(4)
                )

            def forward(mod, t_scalar, view_rot, view_trans, cam_pos, tile_ids, pixel_xy, focal, cx, cy):
                # Normalize canonical xyz to [-1, 1] for HexPlane bilinear sampling
                xyz_n = torch.stack((
                    mod.means3d[:, 0],
                    mod.means3d[:, 1],
                    mod.means3d[:, 2] - 3.0,
                ), dim=-1).clamp(-1.0, 1.0)
                t_col = t_scalar.expand(xyz_n.shape[0], 1)
                # Build 6 coordinate grids: (6, N, 1, 2)
                grids = torch.stack((
                    torch.stack((xyz_n[:, 0], xyz_n[:, 1]), dim=-1),
                    torch.stack((xyz_n[:, 0], xyz_n[:, 2]), dim=-1),
                    torch.stack((xyz_n[:, 1], xyz_n[:, 2]), dim=-1),
                    torch.stack((xyz_n[:, 0], t_col[:, 0]), dim=-1),
                    torch.stack((xyz_n[:, 1], t_col[:, 0]), dim=-1),
                    torch.stack((xyz_n[:, 2], t_col[:, 0]), dim=-1),
                ), dim=0).unsqueeze(2)  # (6, N, 1, 2)
                # Batched 2D bilinear sampling across all 6 planes at once
                sampled = F.grid_sample(
                    mod.planes, grids, mode="bilinear", padding_mode="border", align_corners=True,
                )  # (6, C, N, 1)
                hex_feat = sampled.squeeze(-1).permute(2, 0, 1).reshape(xyz_n.shape[0], -1)  # (N, 6*C)
                delta = mod.deform_net(hex_feat) * 0.05
                means_t = mod.means3d + delta[:, 0:3]
                scales_t = mod.log_scales + delta[:, 3:6]
                quats_t = mod.quats + delta[:, 6:10]
                rgb = _eval_sh_deg3(torch, mod.sh_coeffs, means_t - cam_pos.unsqueeze(0))
                return _ewasplat_3dgs(
                    torch, means_t, scales_t, quats_t, mod.opacity_logit,
                    rgb, view_rot, view_trans, tile_ids, pixel_xy, focal, cx, cy,
                )

        self.model = Scene4DGS(self.num_gaussians, self.plane_res, self.plane_ch,
                               self.rng, self.device, self.dtype)
        self.init(self.model.deform_net)
        self.model.deform_net.to(device=self.device, dtype=self.dtype)
        self.model.train() if train else self.model.eval()
        self.pixel_xy = torch.tensor(
            _make_tile_grid(self.tiles_per_side, self.tile_size),
            device=self.device, dtype=self.dtype,
        )
        self.ssim_kernel = _make_gaussian_kernel_5x5(torch, self.device, self.dtype)

        self.pool = []
        for i in range(self.pool_size):
            t_val = np.array([-0.6 + 0.4 * i], dtype=np.float32)
            ang = 0.15 * (i - 1.5)
            c, s = math.cos(ang), math.sin(ang)
            vrot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
            vtrans = np.array([0.05 * i, -0.03 * i, 0.2], dtype=np.float32)
            cpos = (-vrot.T @ vtrans).astype(np.float32)
            tids = self.rng.integers(0, self.num_gaussians, (self.num_tiles, self.k_per_tile)).astype(np.int64)
            target = self.rng.uniform(0.0, 1.0, (1, 3, self.img_size, self.img_size)).astype(np.float32)
            item = (
                torch.tensor(t_val, device=self.device, dtype=self.dtype),
                torch.tensor(vrot, device=self.device, dtype=self.dtype),
                torch.tensor(vtrans, device=self.device, dtype=self.dtype),
                torch.tensor(cpos, device=self.device, dtype=self.dtype),
                torch.tensor(tids, device=self.device),
            )
            if train:
                item = item + (torch.tensor(target, device=self.device, dtype=self.dtype),)
            self.pool.append(item)
        self.items = self.img_size * self.img_size

    def config(self):
        return {
            "gaussians": self.num_gaussians,
            "hexplane": f"6x{self.plane_ch}x{self.plane_res}x{self.plane_res}",
            "resolution": f"{self.img_size}x{self.img_size}",
        }


class FourDGSInfer(_GaussianSplatting4D):
    name = "4dgs_infer"
    mode = "infer"
    unit = "pixels/s"
    description = "4D Gaussian Splatting dynamic scene inference: HexPlane grid_sample + deformation MLP + 3DGS splatting"

    def setup(self):
        self._build_scene(train=False)

    def run(self, t_scalar, view_rot, view_trans, cam_pos, tile_ids):
        with self.torch.no_grad():
            rgb_tp, depth_tp = self.model(
                t_scalar, view_rot, view_trans, cam_pos, tile_ids,
                self.pixel_xy, self.focal, self.cx, self.cy,
            )
        return [rgb_tp, depth_tp]


class FourDGSTrain(_GaussianSplatting4D):
    name = "4dgs_train"
    mode = "train"
    unit = "pixels/s"
    description = "4D Gaussian Splatting training step: HexPlane deformation + 3DGS splatting + L1/SSIM/TV loss + AdamW"

    def setup(self):
        self._build_scene(train=True)
        self.optimizer = self.torch.optim.AdamW(self.model.parameters(), lr=1e-3)

    def run(self, t_scalar, view_rot, view_trans, cam_pos, tile_ids, target_rgb):
        F = self.torch.nn.functional
        rgb_tp, _ = self.model(
            t_scalar, view_rot, view_trans, cam_pos, tile_ids,
            self.pixel_xy, self.focal, self.cx, self.cy,
        )
        rgb_img = _tiles_to_image(rgb_tp, self.tiles_per_side, self.tile_size)
        l1 = F.l1_loss(rgb_img, target_rgb)
        ssim = _ssim_loss_5x5(self.torch, rgb_img, target_rgb, self.ssim_kernel)
        tv = (self.model.planes[:, :, 1:, :] - self.model.planes[:, :, :-1, :]).pow(2).mean()
        loss = 0.8 * l1 + 0.2 * ssim + 0.01 * tv
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return [loss]


# --------------------------------------------------------------------------
# 7 & 8. Scaffold-GS (Lu et al., CVPR 2024)
# --------------------------------------------------------------------------

class _ScaffoldGS(Workload):
    family = "graphics"
    default_dtype = "float32"
    compile_what = "run"
    stochastic = False
    iterations = (3, 10)

    def _build_scene(self, train=False):
        torch = self.torch
        nn = torch.nn
        self.num_anchors = 128 if self.tiny else 2048
        self.k_sub = 8
        self.num_gaussians = self.num_anchors * self.k_sub
        self.feat_dim = 32
        self.tiles_per_side = 2 if self.tiny else 8
        self.tile_size = 8 if self.tiny else 16
        self.k_per_tile = 16 if self.tiny else 48
        self.img_size = self.tiles_per_side * self.tile_size
        self.focal = float(self.img_size) * 0.9
        self.cx = float(self.img_size) * 0.5
        self.cy = float(self.img_size) * 0.5
        self.num_tiles = self.tiles_per_side * self.tiles_per_side

        class SceneScaffoldGS(nn.Module):
            def __init__(mod, m, k_sub, feat_dim, rng, device, dtype):
                super().__init__()
                pts = rng.uniform(-1.1, 1.1, (m, 3)).astype(np.float32)
                pts[:, 2] += 3.0
                mod.anchor_xyz = nn.Parameter(torch.tensor(pts, device=device, dtype=dtype))
                mod.anchor_feat = nn.Parameter(torch.tensor(
                    rng.normal(0.0, 0.2, (m, feat_dim)).astype(np.float32), device=device, dtype=dtype))
                mod.anchor_scale = nn.Parameter(torch.tensor(
                    rng.uniform(-2.5, -1.5, (m, 3)).astype(np.float32), device=device, dtype=dtype))
                mod.offsets = nn.Parameter(torch.tensor(
                    rng.normal(0.0, 0.08, (m, k_sub, 3)).astype(np.float32), device=device, dtype=dtype))
                in_dim = feat_dim + 4  # anchor_feat + view_dir(3) + view_dist(1)
                mod.mlp_opacity = nn.Sequential(nn.Linear(in_dim, 32), nn.ReLU(), nn.Linear(32, k_sub))
                mod.mlp_cov = nn.Sequential(nn.Linear(in_dim, 32), nn.ReLU(), nn.Linear(32, k_sub * 7))
                mod.mlp_color = nn.Sequential(nn.Linear(in_dim, 32), nn.ReLU(), nn.Linear(32, k_sub * 3))
                mod.k_sub = k_sub

            def forward(mod, view_rot, view_trans, cam_pos, tile_ids, pixel_xy, focal, cx, cy):
                m = mod.anchor_xyz.shape[0]
                k = mod.k_sub
                diff = mod.anchor_xyz - cam_pos.unsqueeze(0)
                dist = diff.norm(dim=-1, keepdim=True).clamp(min=1e-4)
                view_dir = diff / dist
                cond = torch.cat((mod.anchor_feat, view_dir, dist), dim=-1)  # (M, feat+4)

                opa_logit = mod.mlp_opacity(cond).reshape(m * k, 1)
                cov_out = mod.mlp_cov(cond).reshape(m * k, 7)
                rgb = torch.sigmoid(mod.mlp_color(cond).reshape(m * k, 3))

                base_scale = torch.exp(mod.anchor_scale.clamp(-5.0, 0.5))  # (M, 3)
                means3d = (mod.anchor_xyz.unsqueeze(1) + mod.offsets * base_scale.unsqueeze(1)).reshape(m * k, 3)
                log_scales = cov_out[:, 0:3].clamp(-5.0, 1.0) + mod.anchor_scale.unsqueeze(1).expand(m, k, 3).reshape(m * k, 3)
                quats = cov_out[:, 3:7]
                return _ewasplat_3dgs(
                    torch, means3d, log_scales, quats, opa_logit,
                    rgb, view_rot, view_trans, tile_ids, pixel_xy, focal, cx, cy,
                ), log_scales

        self.model = SceneScaffoldGS(self.num_anchors, self.k_sub, self.feat_dim,
                                     self.rng, self.device, self.dtype)
        for sub in (self.model.mlp_opacity, self.model.mlp_cov, self.model.mlp_color):
            self.init(sub)
            sub.to(device=self.device, dtype=self.dtype)
        self.model.train() if train else self.model.eval()
        self.pixel_xy = torch.tensor(
            _make_tile_grid(self.tiles_per_side, self.tile_size),
            device=self.device, dtype=self.dtype,
        )
        self.ssim_kernel = _make_gaussian_kernel_5x5(torch, self.device, self.dtype)

        self.pool = []
        for i in range(self.pool_size):
            ang = 0.15 * (i - 1.5)
            c, s = math.cos(ang), math.sin(ang)
            vrot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
            vtrans = np.array([0.05 * i, -0.03 * i, 0.2], dtype=np.float32)
            cpos = (-vrot.T @ vtrans).astype(np.float32)
            tids = self.rng.integers(0, self.num_gaussians, (self.num_tiles, self.k_per_tile)).astype(np.int64)
            target = self.rng.uniform(0.0, 1.0, (1, 3, self.img_size, self.img_size)).astype(np.float32)
            item = (
                torch.tensor(vrot, device=self.device, dtype=self.dtype),
                torch.tensor(vtrans, device=self.device, dtype=self.dtype),
                torch.tensor(cpos, device=self.device, dtype=self.dtype),
                torch.tensor(tids, device=self.device),
            )
            if train:
                item = item + (torch.tensor(target, device=self.device, dtype=self.dtype),)
            self.pool.append(item)
        self.items = self.img_size * self.img_size

    def config(self):
        return {
            "anchors": self.num_anchors,
            "k_sub": self.k_sub,
            "gaussians": self.num_gaussians,
            "resolution": f"{self.img_size}x{self.img_size}",
        }


class ScaffoldGSInfer(_ScaffoldGS):
    name = "scaffold_gs_infer"
    mode = "infer"
    unit = "pixels/s"
    description = "Scaffold-GS view-dependent neural anchor MLPs decoding 16K neural Gaussians + EWA tile splatting"

    def setup(self):
        self._build_scene(train=False)

    def run(self, view_rot, view_trans, cam_pos, tile_ids):
        with self.torch.no_grad():
            (rgb_tp, depth_tp), _ = self.model(
                view_rot, view_trans, cam_pos, tile_ids,
                self.pixel_xy, self.focal, self.cx, self.cy,
            )
        return [rgb_tp, depth_tp]


class ScaffoldGSTrain(_ScaffoldGS):
    name = "scaffold_gs_train"
    mode = "train"
    unit = "pixels/s"
    description = "Scaffold-GS training step: anchor feature MLPs + neural Gaussian splatting + L1/SSIM/volume loss + AdamW"

    def setup(self):
        self._build_scene(train=True)
        self.optimizer = self.torch.optim.AdamW(self.model.parameters(), lr=1e-3)

    def run(self, view_rot, view_trans, cam_pos, tile_ids, target_rgb):
        torch = self.torch
        F = torch.nn.functional
        (rgb_tp, _), log_scales = self.model(
            view_rot, view_trans, cam_pos, tile_ids,
            self.pixel_xy, self.focal, self.cx, self.cy,
        )
        rgb_img = _tiles_to_image(rgb_tp, self.tiles_per_side, self.tile_size)
        l1 = F.l1_loss(rgb_img, target_rgb)
        ssim = _ssim_loss_5x5(self.torch, rgb_img, target_rgb, self.ssim_kernel)
        vol_reg = torch.exp(log_scales.clamp(-6.0, 1.0)).prod(dim=-1).mean()
        loss = 0.8 * l1 + 0.2 * ssim + 0.01 * vol_reg
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return [loss]


# --------------------------------------------------------------------------
# 9 & 10. Instant-NGP Multi-Resolution Hash-Grid NeRF (Müller et al., SIGGRAPH 2022)
# --------------------------------------------------------------------------

class _InstantNGP(Workload):
    family = "graphics"
    default_dtype = "float32"
    compile_what = "run"
    stochastic = False
    iterations = (3, 10)

    def _build_ngp(self, train=False):
        torch = self.torch
        nn = torch.nn
        F = nn.functional
        self.num_levels = 4 if self.tiny else 12
        self.feat_per_level = 2
        self.table_size = 1024 if self.tiny else 16384
        self.num_rays = 128 if self.tiny else 1024
        self.num_samples = 32 if self.tiny else 64
        self.resolutions = [
            int(round(16 * (32.0 ** (i / max(1, self.num_levels - 1)))))
            for i in range(self.num_levels)
        ]

        class InstantNGPModel(nn.Module):
            def __init__(mod, resolutions, table_size, feat_dim, rng, device, dtype):
                super().__init__()
                mod.resolutions = resolutions
                mod.table_size = table_size
                mod.feat_dim = feat_dim
                # Single packed hash table (L * T, F) for coalesced gather across levels
                total_entries = len(resolutions) * table_size
                mod.hash_table = nn.Parameter(torch.tensor(
                    rng.uniform(-1e-3, 1e-3, (total_entries, feat_dim)).astype(np.float32),
                    device=device, dtype=dtype,
                ))
                in_dim = len(resolutions) * feat_dim
                mod.sigma_mlp = nn.Sequential(
                    nn.Linear(in_dim, 64),
                    nn.ReLU(),
                    nn.Linear(64, 16),
                )
                mod.color_mlp = nn.Sequential(
                    nn.Linear(16 + 15, 64),
                    nn.ReLU(),
                    nn.Linear(64, 64),
                    nn.ReLU(),
                    nn.Linear(64, 3),
                )

            def _encode_hash(mod, pts):
                # pts: (P, 3) in [0, 1]^3
                P = pts.shape[0]
                T = mod.table_size
                feats = []
                for lv, res in enumerate(mod.resolutions):
                    scaled = pts * float(res - 1)
                    i0 = torch.floor(scaled).to(torch.int64)
                    f = scaled - i0.to(pts.dtype)  # (P, 3)
                    fx, fy, fz = f[:, 0:1], f[:, 1:2], f[:, 2:3]
                    i1 = i0 + 1
                    x0, y0, z0 = i0[:, 0], i0[:, 1], i0[:, 2]
                    x1, y1, z1 = i1[:, 0], i1[:, 1], i1[:, 2]
                    base = lv * T

                    def _lookup(ix, iy, iz):
                        idx = (ix * 73856093 + iy * 19349663 + iz * 83492791) % T + base
                        return mod.hash_table.index_select(0, idx)

                    c000 = _lookup(x0, y0, z0)
                    c001 = _lookup(x0, y0, z1)
                    c010 = _lookup(x0, y1, z0)
                    c011 = _lookup(x0, y1, z1)
                    c100 = _lookup(x1, y0, z0)
                    c101 = _lookup(x1, y0, z1)
                    c110 = _lookup(x1, y1, z0)
                    c111 = _lookup(x1, y1, z1)

                    c00 = c000 * (1.0 - fz) + c001 * fz
                    c01 = c010 * (1.0 - fz) + c011 * fz
                    c10 = c100 * (1.0 - fz) + c101 * fz
                    c11 = c110 * (1.0 - fz) + c111 * fz
                    c0 = c00 * (1.0 - fy) + c01 * fy
                    c1 = c10 * (1.0 - fy) + c11 * fy
                    feats.append(c0 * (1.0 - fx) + c1 * fx)
                return torch.cat(feats, dim=-1)  # (P, L * F)

            def _encode_dir(mod, dirs):
                x, y, z = dirs[:, 0:1], dirs[:, 1:2], dirs[:, 2:3]
                return torch.cat((
                    x, y, z,
                    torch.sin(x), torch.cos(x),
                    torch.sin(y), torch.cos(y),
                    torch.sin(z), torch.cos(z),
                    torch.sin(2.0 * x), torch.cos(2.0 * x),
                    torch.sin(2.0 * y), torch.cos(2.0 * y),
                    torch.sin(2.0 * z), torch.cos(2.0 * z),
                ), dim=-1)  # (P, 15)

            def forward(mod, ray_o, ray_d, t_vals):
                # ray_o: (R, 3), ray_d: (R, 3), t_vals: (R, S)
                R, S = t_vals.shape
                pts = ray_o.unsqueeze(1) + ray_d.unsqueeze(1) * t_vals.unsqueeze(-1)  # (R, S, 3)
                pts_norm = (pts * 0.25 + 0.5).clamp(0.0, 0.999)
                flat_pts = pts_norm.reshape(R * S, 3)
                flat_dirs = ray_d.unsqueeze(1).expand(R, S, 3).reshape(R * S, 3)

                h = mod.sigma_mlp(mod._encode_hash(flat_pts))
                sigma = F.softplus(h[:, 0]).reshape(R, S)
                dir_enc = mod._encode_dir(flat_dirs)
                rgb = torch.sigmoid(mod.color_mlp(torch.cat((h, dir_enc), dim=-1))).reshape(R, S, 3)

                # Volumetric ray marching integration
                deltas = t_vals[:, 1:] - t_vals[:, :-1]
                last_delta = deltas[:, -1:]
                deltas = torch.cat((deltas, last_delta), dim=-1).clamp(min=1e-4)
                alpha = 1.0 - torch.exp((-sigma * deltas).clamp(min=-20.0, max=0.0))
                one_minus = (1.0 - alpha).clamp(min=1e-4)
                trans_full = torch.cumprod(one_minus, dim=1)
                ones = torch.ones((R, 1), device=alpha.device, dtype=alpha.dtype)
                trans = torch.cat((ones, trans_full[:, :-1]), dim=1)
                weights = trans * alpha  # (R, S)
                rgb_out = (weights.unsqueeze(-1) * rgb).sum(dim=1)  # (R, 3)
                depth_out = (weights * t_vals).sum(dim=1, keepdim=True)  # (R, 1)
                return rgb_out, depth_out

        self.model = InstantNGPModel(self.resolutions, self.table_size, self.feat_per_level,
                                     self.rng, self.device, self.dtype)
        self.init(self.model.sigma_mlp)
        self.init(self.model.color_mlp)
        self.model.to(device=self.device, dtype=self.dtype)
        self.model.train() if train else self.model.eval()

        self.pool = []
        base_t = np.linspace(0.5, 3.5, self.num_samples, dtype=np.float32)[None, :]
        for _ in range(self.pool_size):
            ro = self.rng.uniform(-0.4, 0.4, (self.num_rays, 3)).astype(np.float32)
            rd = self.rng.standard_normal((self.num_rays, 3)).astype(np.float32)
            rd /= np.linalg.norm(rd, axis=-1, keepdims=True) + 1e-6
            tv = np.broadcast_to(base_t, (self.num_rays, self.num_samples)).copy()
            tv += self.rng.uniform(0.0, 0.02, tv.shape).astype(np.float32)
            target = self.rng.uniform(0.0, 1.0, (self.num_rays, 3)).astype(np.float32)
            item = (
                torch.tensor(ro, device=self.device, dtype=self.dtype),
                torch.tensor(rd, device=self.device, dtype=self.dtype),
                torch.tensor(tv, device=self.device, dtype=self.dtype),
            )
            if train:
                item = item + (torch.tensor(target, device=self.device, dtype=self.dtype),)
            self.pool.append(item)
        self.items = self.num_rays * self.num_samples

    def config(self):
        return {
            "levels": self.num_levels,
            "table_size": self.table_size,
            "rays": self.num_rays,
            "samples": self.num_samples,
        }


class InstantNGPInfer(_InstantNGP):
    name = "instant_ngp_infer"
    mode = "infer"
    unit = "samples/s"
    description = "Instant-NGP multi-resolution spatial hash grid + NeRF density/color MLP + volumetric ray marching"

    def setup(self):
        self._build_ngp(train=False)

    def run(self, ray_o, ray_d, t_vals):
        with self.torch.no_grad():
            rgb, depth = self.model(ray_o, ray_d, t_vals)
        return [rgb, depth]


class InstantNGPTrain(_InstantNGP):
    name = "instant_ngp_train"
    mode = "train"
    unit = "samples/s"
    description = "Instant-NGP training step: 12-level hash grid + volumetric ray marching + photometric MSE + AdamW"

    def setup(self):
        self._build_ngp(train=True)
        self.optimizer = self.torch.optim.AdamW(self.model.parameters(), lr=1e-2)

    def run(self, ray_o, ray_d, t_vals, target_rgb):
        F = self.torch.nn.functional
        rgb, _ = self.model(ray_o, ray_d, t_vals)
        loss = F.mse_loss(rgb, target_rgb)
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return [loss]


# --------------------------------------------------------------------------
# 11. SIREN Implicit Neural SDF + Eikonal Regularization (Sitzmann et al., NeurIPS 2020)
# --------------------------------------------------------------------------

class SirenSDFTrain(Workload):
    name = "siren_sdf_train"
    family = "graphics"
    mode = "train"
    unit = "points/s"
    default_dtype = "float32"
    compile_what = "run"
    stochastic = False
    iterations = (3, 10)
    description = "SIREN 5-layer sinusoidal implicit neural SDF with tetrahedral Eikonal gradient regularization + AdamW"

    def setup(self):
        torch = self.torch
        nn = torch.nn
        self.num_points = 2048 if self.tiny else 16384
        self.hidden = 128 if self.tiny else 256
        self.eps = 1e-3

        class SineLayer(nn.Module):
            def __init__(mod, in_f, out_f, omega_0):
                super().__init__()
                mod.linear = nn.Linear(in_f, out_f)
                mod.omega_0 = omega_0

            def forward(mod, x):
                return torch.sin(mod.omega_0 * mod.linear(x))

        class SirenSDF(nn.Module):
            def __init__(mod, hidden):
                super().__init__()
                mod.net = nn.Sequential(
                    SineLayer(3, hidden, 30.0),
                    SineLayer(hidden, hidden, 1.0),
                    SineLayer(hidden, hidden, 1.0),
                    SineLayer(hidden, hidden, 1.0),
                    nn.Linear(hidden, 1),
                )

            def forward(mod, pts):
                return mod.net(pts)

        self.model = self.init(SirenSDF(self.hidden)).to(device=self.device, dtype=self.dtype).train()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4)

        # 4 tetrahedral offsets for exact O(eps^2) finite-difference Eikonal gradient
        tet = np.array([
            [1.0, -1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [1.0, 1.0, 1.0],
        ], dtype=np.float32) * self.eps
        self.tet_offsets = torch.tensor(tet, device=self.device, dtype=self.dtype)  # (4, 3)

        self.pool = []
        for _ in range(self.pool_size):
            pts = self.rng.uniform(-1.0, 1.0, (self.num_points, 3)).astype(np.float32)
            # Ground-truth sphere SDF (r = 0.6)
            gt_sdf = (np.linalg.norm(pts, axis=-1, keepdims=True) - 0.6).astype(np.float32)
            self.pool.append((
                torch.tensor(pts, device=self.device, dtype=self.dtype),
                torch.tensor(gt_sdf, device=self.device, dtype=self.dtype),
            ))
        self.items = self.num_points

    def run(self, pts, gt_sdf):
        torch = self.torch
        # Evaluate center + 4 tetrahedral neighbors in one batched forward pass (5*N, 3)
        p_tet = pts.unsqueeze(1) + self.tet_offsets.unsqueeze(0)  # (N, 4, 3)
        all_pts = torch.cat((pts.unsqueeze(1), p_tet), dim=1).reshape(-1, 3)
        all_sdf = self.model(all_pts).reshape(pts.shape[0], 5, 1)
        sdf = all_sdf[:, 0, :]  # (N, 1)
        f_tet = all_sdf[:, 1:, 0]  # (N, 4)
        # Tetrahedral gradient estimator: grad = sum_i k_i * f(x + eps * k_i) / (4 * eps)
        grad = (f_tet.unsqueeze(-1) * (self.tet_offsets / self.eps).unsqueeze(0)).sum(dim=1) / (4.0 * self.eps)
        grad_norm = torch.sqrt((grad * grad).sum(dim=-1) + 1e-6)
        sdf_loss = (sdf - gt_sdf).abs().mean()
        eikonal_loss = ((grad_norm - 1.0) ** 2).mean()
        loss = sdf_loss + 0.1 * eikonal_loss
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return [loss]

    def config(self):
        return {"points": self.num_points, "hidden": self.hidden, "layers": 5}


# --------------------------------------------------------------------------
# 12. PointNet++ Hierarchical 3D Point Cloud Backbone (Qi et al., NeurIPS 2017)
# --------------------------------------------------------------------------

def _gather_points(torch, features, idx):
    """Gather features (B, N, C) at indices idx (B, M, K) -> (B, M, K, C)."""
    B, N, C = features.shape
    _, M, K = idx.shape
    batch_offsets = torch.arange(B, device=features.device, dtype=idx.dtype).reshape(B, 1, 1) * N
    flat_idx = (idx + batch_offsets).reshape(-1)
    return features.reshape(B * N, C).index_select(0, flat_idx).reshape(B, M, K, C)


class PointNet2Infer(Workload):
    name = "pointnet2_infer"
    family = "graphics"
    mode = "infer"
    unit = "clouds/s"
    default_dtype = "float32"
    compile_what = "run"
    stochastic = False
    iterations = (3, 10)
    description = "PointNet++ 3-stage Set Abstraction (cdist+topk kNN grouping, shared MLPs, max-pooling, 2048 pts)"

    def setup(self):
        torch = self.torch
        nn = torch.nn
        self.batch = self._batch(2, 4)
        self.num_points = 256 if self.tiny else 2048

        class SetAbstraction(nn.Module):
            def __init__(mod, in_ch, mlp_dims, n_out, k):
                super().__init__()
                mod.n_out = n_out
                mod.k = k
                layers = []
                ch = in_ch + 3
                for out_ch in mlp_dims:
                    layers.append(nn.Linear(ch, out_ch))
                    layers.append(nn.LayerNorm(out_ch))
                    layers.append(nn.ReLU())
                    ch = out_ch
                mod.mlp = nn.Sequential(*layers)

            def forward(mod, xyz, feat):
                # Deterministic strided centroids (B, n_out, 3)
                stride = xyz.shape[1] // mod.n_out
                new_xyz = xyz[:, :mod.n_out * stride:stride, :].contiguous()
                dist = torch.cdist(new_xyz, xyz)  # (B, n_out, N)
                _, idx = torch.topk(dist, k=mod.k, dim=-1, largest=False)  # (B, n_out, K)
                grouped_xyz = _gather_points(torch, xyz, idx) - new_xyz.unsqueeze(2)
                grouped_feat = _gather_points(torch, feat, idx)
                inp = torch.cat((grouped_xyz, grouped_feat), dim=-1)  # (B, n_out, K, C+3)
                out = mod.mlp(inp).max(dim=2).values  # (B, n_out, C_out)
                return new_xyz, out

        class PointNet2(nn.Module):
            def __init__(mod, tiny):
                super().__init__()
                if tiny:
                    mod.sa1 = SetAbstraction(3, (32, 64), 64, 16)
                    mod.sa2 = SetAbstraction(64, (64, 128), 16, 8)
                    mod.sa3 = SetAbstraction(128, (128, 256), 4, 4)
                    head_in = 256
                else:
                    mod.sa1 = SetAbstraction(3, (64, 64, 128), 512, 32)
                    mod.sa2 = SetAbstraction(128, (128, 128, 256), 128, 32)
                    mod.sa3 = SetAbstraction(256, (256, 512, 512), 32, 16)
                    head_in = 512
                mod.head = nn.Sequential(
                    nn.Linear(head_in, 256),
                    nn.LayerNorm(256),
                    nn.ReLU(),
                    nn.Linear(256, 40),
                )

            def forward(mod, xyz, normals):
                xyz1, f1 = mod.sa1(xyz, normals)
                xyz2, f2 = mod.sa2(xyz1, f1)
                _, f3 = mod.sa3(xyz2, f2)
                glob = f3.max(dim=1).values
                return mod.head(glob)

        self.model = self.init(PointNet2(self.tiny)).to(device=self.device, dtype=self.dtype).eval()
        self.pool = [
            (self.normal((self.batch, self.num_points, 3)),
             self.normal((self.batch, self.num_points, 3)))
            for _ in range(self.pool_size)
        ]
        self.items = self.batch

    def run(self, xyz, normals):
        with self.torch.no_grad():
            logits = self.model(xyz, normals)
        return [logits]

    def config(self):
        return {"batch": self.batch, "points": self.num_points, "stages": 3}


# --------------------------------------------------------------------------
# 13. Point Transformer 3D Local Vector Attention (Zhao et al., ICCV 2021)
# --------------------------------------------------------------------------

class PointTransformerInfer(Workload):
    name = "point_transformer_infer"
    family = "graphics"
    mode = "infer"
    unit = "clouds/s"
    default_dtype = "float32"
    compile_what = "run"
    stochastic = False
    iterations = (3, 10)
    description = "Point Transformer 4-layer 3D local vector attention with kNN relative position MLP (B=4, N=1024, k=16)"

    def setup(self):
        torch = self.torch
        nn = torch.nn
        self.batch = self._batch(2, 4)
        self.num_points = 128 if self.tiny else 1024
        self.dim = 64 if self.tiny else 128
        self.k = 8 if self.tiny else 16
        self.layers = 2 if self.tiny else 4

        class PointTransformerBlock(nn.Module):
            def __init__(mod, dim):
                super().__init__()
                mod.norm1 = nn.LayerNorm(dim)
                mod.to_q = nn.Linear(dim, dim)
                mod.to_k = nn.Linear(dim, dim)
                mod.to_v = nn.Linear(dim, dim)
                mod.pos_mlp = nn.Sequential(nn.Linear(3, dim), nn.ReLU(), nn.Linear(dim, dim))
                mod.attn_mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
                mod.proj = nn.Linear(dim, dim)
                mod.norm2 = nn.LayerNorm(dim)
                mod.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
                mod.scale = 1.0 / math.sqrt(dim)

            def forward(mod, x, rel_pos, knn_idx):
                h = mod.norm1(x)
                q = mod.to_q(h).unsqueeze(2)  # (B, N, 1, C)
                k = _gather_points(torch, mod.to_k(h), knn_idx)  # (B, N, K, C)
                v = _gather_points(torch, mod.to_v(h), knn_idx)  # (B, N, K, C)
                delta = mod.pos_mlp(rel_pos)  # (B, N, K, C)
                w = torch.softmax(mod.attn_mlp(q - k + delta) * mod.scale, dim=2)
                attn_out = (w * (v + delta)).sum(dim=2)
                x = x + mod.proj(attn_out)
                x = x + mod.ffn(mod.norm2(x))
                return x

        class PointTransformerNet(nn.Module):
            def __init__(mod, dim, k, layers):
                super().__init__()
                mod.k = k
                mod.stem = nn.Sequential(nn.Linear(6, dim), nn.LayerNorm(dim), nn.ReLU())
                mod.blocks = nn.ModuleList([PointTransformerBlock(dim) for _ in range(layers)])
                mod.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 40))

            def forward(mod, xyz, feat):
                dist = torch.cdist(xyz, xyz)
                _, knn_idx = torch.topk(dist, k=mod.k, dim=-1, largest=False)
                neighbors = _gather_points(torch, xyz, knn_idx)
                rel_pos = xyz.unsqueeze(2) - neighbors  # (B, N, K, 3)
                x = mod.stem(torch.cat((xyz, feat), dim=-1))
                for blk in mod.blocks:
                    x = blk(x, rel_pos, knn_idx)
                return mod.head(x.mean(dim=1))

        self.model = self.init(PointTransformerNet(self.dim, self.k, self.layers)).to(
            device=self.device, dtype=self.dtype).eval()
        self.pool = [
            (self.normal((self.batch, self.num_points, 3)),
             self.normal((self.batch, self.num_points, 3)))
            for _ in range(self.pool_size)
        ]
        self.items = self.batch

    def run(self, xyz, feat):
        with self.torch.no_grad():
            logits = self.model(xyz, feat)
        return [logits]

    def config(self):
        return {"batch": self.batch, "points": self.num_points, "dim": self.dim, "k": self.k, "layers": self.layers}


# --------------------------------------------------------------------------
# 14. Triplane LRM Image-to-3D Transformer + GridSample Decoder (Hong et al., ICLR 2024)
# --------------------------------------------------------------------------

class TriplaneLRMInfer(Workload):
    name = "triplane_lrm_infer"
    family = "graphics"
    mode = "infer"
    unit = "shapes/s"
    default_dtype = "bfloat16"
    compile_what = "run"
    stochastic = False
    iterations = (3, 10)
    description = "BF16 Triplane LRM image-to-3D decoder: 6-layer cross/self-attention Transformer + triplane grid_sample + NeRF MLP"

    def setup(self):
        torch = self.torch
        nn = torch.nn
        F = nn.functional
        self.batch = self._batch(1, 2)
        self.img_tokens = 64 if self.tiny else 256
        self.plane_grid = 8 if self.tiny else 16  # 3 * 16 * 16 = 768 triplane tokens -> 32x32 upsampled
        self.dim = 128 if self.tiny else 512
        self.heads = 4 if self.tiny else 8
        self.layers = 2 if self.tiny else 6
        self.query_pts = 512 if self.tiny else 4096

        class CrossSelfBlock(nn.Module):
            def __init__(mod, dim, heads):
                super().__init__()
                mod.heads = heads
                mod.head_dim = dim // heads
                mod.norm_c = nn.LayerNorm(dim)
                mod.q_c = nn.Linear(dim, dim)
                mod.kv_c = nn.Linear(dim, dim * 2)
                mod.proj_c = nn.Linear(dim, dim)
                mod.norm_s = nn.LayerNorm(dim)
                mod.qkv_s = nn.Linear(dim, dim * 3)
                mod.proj_s = nn.Linear(dim, dim)
                mod.norm_f = nn.LayerNorm(dim)
                mod.ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

            def forward(mod, x, ctx):
                B, N, D = x.shape
                H, Dh = mod.heads, mod.head_dim
                # Cross-attention to image tokens
                h = mod.norm_c(x)
                q = mod.q_c(h).reshape(B, N, H, Dh).transpose(1, 2)
                kv = mod.kv_c(ctx).reshape(B, ctx.shape[1], 2, H, Dh)
                k = kv[:, :, 0].transpose(1, 2)
                v = kv[:, :, 1].transpose(1, 2)
                ca = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
                x = x + mod.proj_c(ca)
                # Self-attention over triplane tokens
                h = mod.norm_s(x)
                qkv = mod.qkv_s(h).reshape(B, N, 3, H, Dh)
                qs = qkv[:, :, 0].transpose(1, 2)
                ks = qkv[:, :, 1].transpose(1, 2)
                vs = qkv[:, :, 2].transpose(1, 2)
                sa = F.scaled_dot_product_attention(qs, ks, vs).transpose(1, 2).reshape(B, N, D)
                x = x + mod.proj_s(sa)
                # FFN
                x = x + mod.ffn(mod.norm_f(x))
                return x

        class TriplaneLRM(nn.Module):
            def __init__(mod, plane_grid, dim, heads, layers):
                super().__init__()
                mod.plane_grid = plane_grid
                mod.triplane_tokens = nn.Parameter(torch.zeros((1, 3 * plane_grid * plane_grid, dim)))
                mod.blocks = nn.ModuleList([CrossSelfBlock(dim, heads) for _ in range(layers)])
                mod.norm_out = nn.LayerNorm(dim)
                mod.upsample = nn.ConvTranspose2d(dim, 64, kernel_size=2, stride=2)
                mod.nerf_mlp = nn.Sequential(
                    nn.Linear(64 * 3, 128),
                    nn.SiLU(),
                    nn.Linear(128, 128),
                    nn.SiLU(),
                    nn.Linear(128, 4),  # RGB + density
                )

            def forward(mod, img_feats, pts3d):
                B = img_feats.shape[0]
                x = mod.triplane_tokens.expand(B, -1, -1)
                for blk in mod.blocks:
                    x = blk(x, img_feats)
                x = mod.norm_out(x)
                g = mod.plane_grid
                # (B*3, D, g, g) -> upsample -> (B, 3, 64, 2g, 2g)
                planes = x.reshape(B * 3, g, g, -1).permute(0, 3, 1, 2).contiguous()
                planes = mod.upsample(planes)  # (B*3, 64, 2g, 2g)
                # Query 3 orthogonal projections: XY, XZ, YZ
                c_xy = pts3d[:, :, (0, 1)]
                c_xz = pts3d[:, :, (0, 2)]
                c_yz = pts3d[:, :, (1, 2)]
                grid = torch.stack((c_xy, c_xz, c_yz), dim=1).reshape(B * 3, pts3d.shape[1], 1, 2)
                sampled = F.grid_sample(
                    planes, grid, mode="bilinear", padding_mode="border", align_corners=True,
                )  # (B*3, 64, Q, 1)
                tri_feat = sampled.squeeze(-1).reshape(B, 3, 64, pts3d.shape[1]).permute(0, 3, 1, 2).reshape(B, pts3d.shape[1], 192)
                return mod.nerf_mlp(tri_feat)

        self.model = self.init(TriplaneLRM(self.plane_grid, self.dim, self.heads, self.layers)).to(
            device=self.device, dtype=self.dtype).eval()
        self.pool = [
            (self.normal((self.batch, self.img_tokens, self.dim)),
             self.normal((self.batch, self.query_pts, 3)).clamp(-1.0, 1.0))
            for _ in range(self.pool_size)
        ]
        self.items = self.batch

    def run(self, img_feats, pts3d):
        with self.torch.no_grad():
            out = self.model(img_feats, pts3d)
        return [out]

    def config(self):
        return {
            "batch": self.batch,
            "img_tokens": self.img_tokens,
            "triplane_tokens": 3 * self.plane_grid * self.plane_grid,
            "dim": self.dim,
            "layers": self.layers,
            "query_points": self.query_pts,
        }


GRAPHICS_WORKLOADS = (
    ThreeDGSInfer,
    ThreeDGSTrain,
    TwoDGSInfer,
    TwoDGSTrain,
    FourDGSInfer,
    FourDGSTrain,
    ScaffoldGSInfer,
    ScaffoldGSTrain,
    InstantNGPInfer,
    InstantNGPTrain,
    SirenSDFTrain,
    PointNet2Infer,
    PointTransformerInfer,
    TriplaneLRMInfer,
)
