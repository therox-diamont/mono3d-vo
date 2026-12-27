"""Schur-Complement Manifold Levenberg-Marquardt Local Bundle Adjustment (SO(3) x R^3).

Jointly refines the newest K_opt keyframe poses and multi-view 3D map points in ~3-8 ms
using the exact Schur complement (inverting M independent 3x3 point blocks in parallel and
solving only the dense 6*K_opt x 6*K_opt reduced camera system) with Huber IRLS robust
weights. Keeping >= 2 older keyframes fixed locks both the global SE(3) frame and the
1-DoF monocular scale, and mirrors a C++17 Eigen/g2o solver 1-to-1 for V2 ARM porting.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from mono3d.config import LocalBAConfig
from mono3d.contracts import CameraIntrinsics, KeyframeRecord


@dataclass(slots=True)
class LocalBAResult:
    ran: bool
    num_opt_keyframes: int = 0
    num_opt_points: int = 0
    num_observations: int = 0
    initial_rmse_px: float = 0.0
    final_rmse_px: float = 0.0


def _skew_batch(v: np.ndarray) -> np.ndarray:
    """Vectorized skew-symmetric matrices [v]_x for v of shape (N, 3) -> (N, 3, 3)."""
    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    z = np.zeros_like(vx)
    return np.stack(
        [
            np.stack([z, -vz, vy], axis=1),
            np.stack([vz, z, -vx], axis=1),
            np.stack([-vy, vx, z], axis=1),
        ],
        axis=1,
    )


def _so3_exp_batch(phi: np.ndarray) -> np.ndarray:
    """Vectorized Rodrigues exponential exp([phi]_x) for phi of shape (K, 3) -> (K, 3, 3)."""
    k = phi.shape[0]
    if k == 0:
        return np.empty((0, 3, 3), dtype=np.float64)
    W = _skew_batch(phi)
    W2 = np.einsum("kij,kjl->kil", W, W)
    theta2 = np.sum(phi * phi, axis=1)
    theta = np.sqrt(theta2)
    small = theta < 1e-6
    safe_t = np.where(small, 1.0, theta)
    A = np.where(small, 1.0 - theta2 / 6.0, np.sin(safe_t) / safe_t)[:, None, None]
    B = np.where(small, 0.5 - theta2 / 24.0, (1.0 - np.cos(safe_t)) / (safe_t * safe_t))[
        :, None, None
    ]
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), (k, 3, 3))
    return eye + A * W + B * W2


def _eval_residuals_and_huber(
    all_R: np.ndarray,
    all_t: np.ndarray,
    pts_w: np.ndarray,
    obs_kf: np.ndarray,
    obs_pt: np.ndarray,
    obs_xy: np.ndarray,
    fx: float,
    fy: float,
    delta: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Compute 2D residuals (N, 2), rotated vectors RotX (N, 3), X_c (N, 3), Huber cost, and RMSE."""
    R_obs = all_R[obs_kf]
    t_obs = all_t[obs_kf]
    X_obs = pts_w[obs_pt]

    RotX = np.einsum("nij,nj->ni", R_obs, X_obs)
    X_c = RotX + t_obs
    z = np.maximum(X_c[:, 2], 1e-4)

    res = np.empty((obs_kf.shape[0], 2), dtype=np.float64)
    res[:, 0] = fx * ((X_c[:, 0] / z) - obs_xy[:, 0])
    res[:, 1] = fy * ((X_c[:, 1] / z) - obs_xy[:, 1])

    err_norm = np.hypot(res[:, 0], res[:, 1])
    huber_terms = np.where(
        err_norm <= delta,
        0.5 * (err_norm * err_norm),
        delta * (err_norm - 0.5 * delta),
    )
    huber_cost = float(np.sum(huber_terms))
    rmse_px = float(np.sqrt(np.mean(res * res)))
    return res, RotX, X_c, huber_cost, rmse_px


def run_sliding_window_ba(
    keyframes: list[KeyframeRecord],
    active_track_ids: np.ndarray,
    active_xyz_w: np.ndarray,
    intrinsics: CameraIntrinsics,
    cfg: LocalBAConfig,
) -> tuple[LocalBAResult, np.ndarray]:
    """Optimize newest keyframe poses in-place and return updated active_xyz_w array."""
    n_kf = len(keyframes)
    if not cfg.enabled or n_kf < 3 or active_track_ids.shape[0] < 15:
        return LocalBAResult(ran=False), active_xyz_w

    # Fix >= 2 oldest keyframes in the window to lock 6-DoF global pose + 1-DoF monocular scale
    n_fixed = max(2, n_kf - cfg.max_opt_keyframes)
    n_opt_kf = n_kf - n_fixed
    if n_opt_kf <= 0:
        return LocalBAResult(ran=False), active_xyz_w

    tid_to_act_idx: dict[int, int] = {
        int(tid): idx for idx, tid in enumerate(active_track_ids.tolist())
    }

    obs_kf_list: list[int] = []
    obs_act_list: list[int] = []
    obs_xy_list: list[np.ndarray] = []
    pt_obs_counts = np.zeros(active_track_ids.shape[0], dtype=np.int32)
    pt_seen_in_opt_kf = np.zeros(active_track_ids.shape[0], dtype=bool)

    for kf_i, kf in enumerate(keyframes):
        tids = kf.track_ids
        xy = kf.xy_norm
        for j in range(tids.shape[0]):
            act_idx = tid_to_act_idx.get(int(tids[j]))
            if act_idx is not None:
                obs_kf_list.append(kf_i)
                obs_act_list.append(act_idx)
                obs_xy_list.append(xy[j])
                pt_obs_counts[act_idx] += 1
                if kf_i >= n_fixed:
                    pt_seen_in_opt_kf[act_idx] = True

    valid_pt_mask = (pt_obs_counts >= 2) & pt_seen_in_opt_kf
    opt_act_indices = np.flatnonzero(valid_pt_mask)
    # Prioritize points with highest multi-keyframe covisibility (caps worst-case ARM latency)
    if opt_act_indices.shape[0] > 320:
        top_order = np.argsort(-pt_obs_counts[opt_act_indices])[:320]
        opt_act_indices = np.sort(opt_act_indices[top_order])
    n_opt_pts = int(opt_act_indices.shape[0])
    if n_opt_pts < 10:
        return LocalBAResult(ran=False), active_xyz_w

    act_to_local_pt = np.full(active_track_ids.shape[0], -1, dtype=np.int32)
    act_to_local_pt[opt_act_indices] = np.arange(n_opt_pts, dtype=np.int32)

    obs_kf = np.array(obs_kf_list, dtype=np.int32)
    obs_act = np.array(obs_act_list, dtype=np.int32)
    obs_pt = act_to_local_pt[obs_act]
    keep_obs = obs_pt >= 0

    obs_kf = obs_kf[keep_obs]
    obs_pt = obs_pt[keep_obs]
    obs_xy = np.vstack(obs_xy_list).astype(np.float64)[keep_obs]
    n_obs = int(obs_kf.shape[0])
    if n_obs < 25:
        return LocalBAResult(ran=False), active_xyz_w

    opt_mask = obs_kf >= n_fixed
    opt_kf_local = obs_kf[opt_mask] - n_fixed
    opt_pt_for_w = obs_pt[opt_mask]
    opt_km_flat = opt_kf_local * n_opt_pts + opt_pt_for_w
    n_km = n_opt_kf * n_opt_pts

    fixed_R = np.stack([keyframes[i].R_cw for i in range(n_fixed)], axis=0)
    fixed_t = np.stack([keyframes[i].t_cw for i in range(n_fixed)], axis=0)
    curr_opt_R = np.stack([keyframes[i].R_cw.copy() for i in range(n_fixed, n_kf)], axis=0)
    curr_opt_t = np.stack([keyframes[i].t_cw.copy() for i in range(n_fixed, n_kf)], axis=0)
    curr_pts = active_xyz_w[opt_act_indices].astype(np.float64).copy()

    fx, fy = intrinsics.fx, intrinsics.fy
    delta = float(cfg.huber_scale_px)

    all_R = np.concatenate([fixed_R, curr_opt_R], axis=0)
    all_t = np.concatenate([fixed_t, curr_opt_t], axis=0)
    res, RotX, X_c, curr_cost, init_rmse = _eval_residuals_and_huber(
        all_R, all_t, curr_pts, obs_kf, obs_pt, obs_xy, fx, fy, delta
    )
    curr_rmse = init_rmse
    lam = 1e-3

    eye3 = np.eye(3, dtype=np.float64)[None, :, :]
    eye6 = np.eye(6, dtype=np.float64)
    max_iters = max(1, min(cfg.max_iterations, 8))

    for _ in range(max_iters):
        # IRLS Huber weights: sqrt(w_n) applied to both Jacobians and residuals
        err_norm = np.hypot(res[:, 0], res[:, 1])
        sqrt_w = np.where(err_norm <= delta, 1.0, np.sqrt(delta / np.maximum(err_norm, 1e-12)))
        r_w = res * sqrt_w[:, None]

        z = np.maximum(X_c[:, 2], 1e-4)
        inv_z = 1.0 / z
        inv_z2 = inv_z * inv_z

        J_proj = np.zeros((n_obs, 2, 3), dtype=np.float64)
        J_proj[:, 0, 0] = fx * inv_z * sqrt_w
        J_proj[:, 0, 2] = -fx * X_c[:, 0] * inv_z2 * sqrt_w
        J_proj[:, 1, 1] = fy * inv_z * sqrt_w
        J_proj[:, 1, 2] = -fy * X_c[:, 1] * inv_z2 * sqrt_w

        R_obs = all_R[obs_kf]
        J_x = np.einsum("nij,njk->nik", J_proj, R_obs)  # (n_obs, 2, 3)

        # Fast C-level bincount accumulation for V (M, 3, 3) and g_x (M, 3)
        JxT_Jx = np.einsum("nai,naj->nij", J_x, J_x).reshape(n_obs, 9)
        JxT_r = np.einsum("nai,na->ni", J_x, r_w)
        V_flat = np.column_stack(
            [np.bincount(obs_pt, weights=JxT_Jx[:, c], minlength=n_opt_pts) for c in range(9)]
        )
        V = V_flat.reshape(n_opt_pts, 3, 3)
        g_x = np.column_stack(
            [np.bincount(obs_pt, weights=JxT_r[:, c], minlength=n_opt_pts) for c in range(3)]
        )

        # Camera pose normal blocks U (K_opt, 6, 6), cross-term W (K_opt, M, 6, 3), gradient g_p
        Jp_opt = J_proj[opt_mask]
        V_rot_opt = RotX[opt_mask]
        J_phi = -np.einsum("nij,njk->nik", Jp_opt, _skew_batch(V_rot_opt))
        J_p = np.concatenate([J_phi, Jp_opt], axis=2)  # (n_opt_obs, 2, 6)
        Jx_opt = J_x[opt_mask]
        rw_opt = r_w[opt_mask]

        JpT_Jp = np.einsum("nai,naj->nij", J_p, J_p).reshape(-1, 36)
        JpT_r = np.einsum("nai,na->ni", J_p, rw_opt)
        JpT_Jx = np.einsum("nai,naj->nij", J_p, Jx_opt).reshape(-1, 18)

        U = np.column_stack(
            [np.bincount(opt_kf_local, weights=JpT_Jp[:, c], minlength=n_opt_kf) for c in range(36)]
        ).reshape(n_opt_kf, 6, 6)
        g_p = np.column_stack(
            [np.bincount(opt_kf_local, weights=JpT_r[:, c], minlength=n_opt_kf) for c in range(6)]
        )
        W = np.column_stack(
            [np.bincount(opt_km_flat, weights=JpT_Jx[:, c], minlength=n_km) for c in range(18)]
        ).reshape(n_opt_kf, n_opt_pts, 6, 3)

        # Try damped Schur Complement step (with up to 5 inner lambda backtracks if needed)
        accepted = False
        converged = False
        for _inner in range(5):
            v_diag = np.maximum(np.diagonal(V, axis1=1, axis2=2), 1e-6)
            V_damped = V + (lam * v_diag)[:, :, None] * eye3 + 1e-7 * eye3
            try:
                V_inv = np.linalg.inv(V_damped)
            except np.linalg.LinAlgError:
                lam = min(lam * 10.0, 1e5)
                continue

            W_2d = W.transpose(0, 2, 1, 3).reshape(6 * n_opt_kf, 3 * n_opt_pts)
            WV_inv = (
                np.einsum("kmij,mjl->kmil", W, V_inv)
                .transpose(0, 2, 1, 3)
                .reshape(6 * n_opt_kf, 3 * n_opt_pts)
            )

            U_full = np.zeros((6 * n_opt_kf, 6 * n_opt_kf), dtype=np.float64)
            for k in range(n_opt_kf):
                u_diag = np.maximum(np.diag(U[k]), 1e-6)
                U_full[6 * k : 6 * (k + 1), 6 * k : 6 * (k + 1)] = (
                    U[k] + np.diag(lam * u_diag) + 1e-7 * eye6
                )

            S = U_full - (WV_inv @ W_2d.T)
            rhs = g_p.ravel() - (WV_inv @ g_x.ravel())
            try:
                dp_flat = -np.linalg.solve(S, rhs)
            except np.linalg.LinAlgError:
                lam = min(lam * 10.0, 1e5)
                continue

            Wt_dp = (W_2d.T @ dp_flat).reshape(n_opt_pts, 3)
            dx = -np.einsum("mij,mj->mi", V_inv, g_x + Wt_dp)
            dp = dp_flat.reshape(n_opt_kf, 6)

            # Retract onto SO(3) x R^3 and evaluate candidate Huber cost
            dR = _so3_exp_batch(dp[:, :3])
            trial_opt_R = np.einsum("kij,kjl->kil", dR, curr_opt_R)
            trial_opt_t = curr_opt_t + dp[:, 3:]
            trial_pts = curr_pts + dx

            trial_all_R = np.concatenate([fixed_R, trial_opt_R], axis=0)
            trial_all_t = np.concatenate([fixed_t, trial_opt_t], axis=0)
            t_res, t_RotX, t_Xc, trial_cost, trial_rmse = _eval_residuals_and_huber(
                trial_all_R, trial_all_t, trial_pts, obs_kf, obs_pt, obs_xy, fx, fy, delta
            )

            if trial_cost < curr_cost and np.isfinite(trial_cost):
                curr_opt_R = trial_opt_R
                curr_opt_t = trial_opt_t
                curr_pts = trial_pts
                all_R = trial_all_R
                all_t = trial_all_t
                res, RotX, X_c = t_res, t_RotX, t_Xc
                rel_drop = (curr_cost - trial_cost) / max(curr_cost, 1e-12)
                curr_cost = trial_cost
                curr_rmse = trial_rmse
                lam = max(lam / 3.0, 1e-7)
                accepted = True
                if rel_drop < 1e-4:
                    converged = True
                break
            else:
                lam = min(lam * 5.0, 1e5)

        if not accepted or converged:
            break

    updated_xyz = active_xyz_w.copy()
    if curr_rmse <= init_rmse:
        for idx, kf_i in enumerate(range(n_fixed, n_kf)):
            keyframes[kf_i].R_cw = np.ascontiguousarray(curr_opt_R[idx], dtype=np.float64)
            keyframes[kf_i].t_cw = np.ascontiguousarray(curr_opt_t[idx], dtype=np.float64)
        updated_xyz[opt_act_indices] = curr_pts.astype(np.float32)
    else:
        curr_rmse = init_rmse

    return (
        LocalBAResult(
            ran=True,
            num_opt_keyframes=n_opt_kf,
            num_opt_points=n_opt_pts,
            num_observations=n_obs,
            initial_rmse_px=init_rmse,
            final_rmse_px=curr_rmse,
        ),
        updated_xyz,
    )
