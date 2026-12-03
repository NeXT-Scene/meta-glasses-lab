"""Visual-IMU temporal synchronization via angular velocity magnitude cross-correlation.

Estimates the time offset ``offset_s`` (and optional linear clock drift ``drift``)
aligning IMU gyroscope timestamps onto the visual camera clock:

    t_visual ≈ t_imu + offset_s + drift * (t_imu - t_ref_s)

When ``drift == 0`` (the default):

    t_visual ≈ t_imu + offset_s   <=>   offset_s = t_visual - t_imu

Pure NumPy implementation (no SciPy required), with exact overlap-normalized
cross-correlation and 3-point parabolic sub-sample peak refinement (<1 ms error
on cleanly excited signals).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class TimeSyncResult:
    """Estimated visual-to-IMU clock alignment."""

    offset_s: float
    drift: float = 0.0
    t_ref_s: float = 0.0
    correlation: float = 0.0
    snr: float = 0.0
    reliable: bool = False
    resample_hz: float = 200.0
    overlap_s: float = 0.0
    window_offsets: list[dict[str, float]] = field(default_factory=list)
    note: str | None = None

    @property
    def offset_ms(self) -> float:
        return self.offset_s * 1000.0

    def apply_to_imu_timestamps(self, imu_timestamps: np.ndarray | list[float]) -> np.ndarray:
        """Map IMU timestamps (seconds) into the visual clock frame."""
        t = np.asarray(imu_timestamps, dtype=np.float64)
        return t + self.offset_s + self.drift * (t - self.t_ref_s)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["offset_ms"] = round(self.offset_ms, 4)
        return d


def _to_magnitude(signal: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim == 1:
        return np.abs(arr)
    if arr.ndim == 2 and arr.shape[1] == 3:
        return np.linalg.norm(arr, axis=1)
    raise ValueError(f"{name} must have shape (N,) or (N, 3), got {arr.shape}")


def _sort_and_dedup(timestamps: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(timestamps, kind="mergesort")
    t = timestamps[order]
    v = values[order]
    # Keep strictly increasing timestamps (average or keep last on exact duplicates)
    if len(t) <= 1:
        return t, v
    keep = np.concatenate(([True], np.diff(t) > 1e-12))
    return t[keep], v[keep]


def _gaussian_smooth_1d(x: np.ndarray, sigma_samples: float) -> np.ndarray:
    if sigma_samples <= 0.25 or len(x) < 5:
        return x.copy()
    radius = max(1, math.ceil(3.0 * sigma_samples))
    grid = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (grid / sigma_samples) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(x, (radius, radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _ncc_fft_exact(
    v: np.ndarray,
    v_mask: np.ndarray,
    g: np.ndarray,
    g_mask: np.ndarray,
    max_lag_samples: int,
    min_overlap_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact overlap-normalized cross-correlation for lags in ``[-max_lag, +max_lag]``.

    Lag convention:
        ``corr[lag]`` correlates ``v[k + lag]`` with ``g[k]`` over indices ``k``
        where both ``v_mask[k + lag]`` and ``g_mask[k]`` are 1.
    """
    n = len(v)
    max_lag = min(max_lag_samples, max(0, n - min_overlap_samples))
    if max_lag < 0 or n < min_overlap_samples:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)

    nfft = 1 << math.ceil(math.log2(max(2, 2 * n - 1)))

    def _xcorr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        fa = np.fft.rfft(a, n=nfft)
        fb = np.fft.rfft(b, n=nfft)
        raw = np.fft.irfft(fa * np.conj(fb), n=nfft)
        # raw[lag] for lag >= 0 is raw[lag]; for lag < 0 is raw[nfft + lag]
        neg = raw[nfft - max_lag : nfft] if max_lag > 0 else np.empty(0, dtype=np.float64)
        pos = raw[0 : max_lag + 1]
        return np.concatenate((neg, pos))

    vm = v_mask.astype(np.float64)
    gm = g_mask.astype(np.float64)
    vx = v * vm
    gx = g * gm

    count = _xcorr(vm, gm)
    sum_vg = _xcorr(vx, gx)
    sum_v = _xcorr(vx, gm)
    sum_g = _xcorr(vm, gx)
    sum_v2 = _xcorr(vx * vx, gm)
    sum_g2 = _xcorr(vm, gx * gx)

    lags = np.arange(-max_lag, max_lag + 1, dtype=np.int64)
    ncc = np.full_like(count, -1.0, dtype=np.float64)

    valid = count >= float(min_overlap_samples)
    if not np.any(valid):
        return lags, ncc

    c = count[valid]
    num = sum_vg[valid] - (sum_v[valid] * sum_g[valid]) / c
    var_v = np.maximum(0.0, sum_v2[valid] - (sum_v[valid] ** 2) / c)
    var_g = np.maximum(0.0, sum_g2[valid] - (sum_g[valid] ** 2) / c)
    denom = np.sqrt(var_v * var_g)

    good = denom > 1e-12
    vals = np.zeros_like(num)
    vals[good] = np.clip(num[good] / denom[good], -1.0, 1.0)
    ncc[valid] = vals
    return lags, ncc


def _parabolic_peak(lags: np.ndarray, corr: np.ndarray) -> tuple[float, float, float]:
    """Find peak lag (sub-sample via 3-point parabola), peak correlation, and SNR."""
    if len(corr) == 0:
        return 0.0, 0.0, 0.0
    best_idx = int(np.argmax(corr))
    peak_val = float(corr[best_idx])
    best_lag = float(lags[best_idx])

    if 0 < best_idx < len(corr) - 1:
        y0 = float(corr[best_idx - 1])
        y1 = float(corr[best_idx])
        y2 = float(corr[best_idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if denom < -1e-12:
            delta = 0.5 * (y0 - y2) / denom
            delta = max(-0.5, min(0.5, delta))
            best_lag = float(lags[best_idx]) + delta
            peak_val = float(min(1.0, y1 - 0.25 * (y0 - y2) * delta))

    # Compute SNR against correlation values outside a +/- 5-sample neighborhood of peak
    mask = np.abs(np.arange(len(corr)) - best_idx) > 5
    if np.any(mask):
        bg = corr[mask]
        bg_std = float(np.std(bg))
        bg_med = float(np.median(bg))
        snr = (peak_val - bg_med) / max(bg_std, 1e-6)
    else:
        snr = 0.0

    return best_lag, peak_val, float(snr)


def _correlate_interval(
    t_vis: np.ndarray,
    v_mag: np.ndarray,
    t_imu: np.ndarray,
    g_mag: np.ndarray,
    *,
    max_offset_s: float,
    resample_hz: float,
    smooth_sigma_s: float,
    min_overlap_s: float,
) -> tuple[float, float, float, float]:
    """Correlate two time series already on roughly the same clock origin."""
    t_min = min(float(t_vis[0]), float(t_imu[0]))
    t_max = max(float(t_vis[-1]), float(t_imu[-1]))
    dt = 1.0 / float(resample_hz)
    n_grid = math.floor((t_max - t_min) / dt) + 1
    if n_grid < 8:
        return 0.0, 0.0, 0.0, 0.0

    grid = t_min + np.arange(n_grid, dtype=np.float64) * dt
    v_mask = (grid >= t_vis[0]) & (grid <= t_vis[-1])
    g_mask = (grid >= t_imu[0]) & (grid <= t_imu[-1])

    v_resamp = np.interp(grid, t_vis, v_mag)
    g_resamp = np.interp(grid, t_imu, g_mag)

    sigma_samples = smooth_sigma_s * resample_hz
    if sigma_samples > 0.25:
        v_resamp = _gaussian_smooth_1d(v_resamp, sigma_samples)
        g_resamp = _gaussian_smooth_1d(g_resamp, sigma_samples)

    max_lag_samples = math.ceil(max_offset_s * resample_hz)
    min_overlap_samples = max(8, math.floor(min_overlap_s * resample_hz))

    lags, ncc = _ncc_fft_exact(v_resamp, v_mask, g_resamp, g_mask, max_lag_samples, min_overlap_samples)
    if len(lags) == 0:
        return 0.0, 0.0, 0.0, 0.0

    peak_lag_samples, peak_corr, snr = _parabolic_peak(lags, ncc)
    offset_s = peak_lag_samples * dt

    ov_start = max(float(t_vis[0]), float(t_imu[0]) + offset_s)
    ov_end = min(float(t_vis[-1]), float(t_imu[-1]) + offset_s)
    overlap_s = max(0.0, ov_end - ov_start)
    return float(offset_s), float(peak_corr), float(snr), float(overlap_s)


def estimate_time_offset(
    visual_timestamps: np.ndarray | list[float],
    visual_ang_vel: np.ndarray | list[float],
    imu_timestamps: np.ndarray | list[float],
    imu_gyro: np.ndarray | list[float],
    *,
    max_offset_s: float = 2.0,
    resample_hz: float = 200.0,
    smooth_sigma_s: float = 0.015,
    min_overlap_s: float = 1.0,
    min_correlation: float = 0.35,
    estimate_drift: bool = False,
    num_drift_windows: int = 5,
) -> TimeSyncResult:
    """Estimate time offset ``offset_s`` (and optional linear ``drift``) between visual & IMU clocks.

    Sign convention:
        ``t_visual ≈ t_imu + offset_s + drift * (t_imu - t_ref_s)``

    Parameters
    ----------
    visual_timestamps:
        1D timestamps in seconds for visual angular velocity samples.
    visual_ang_vel:
        Visual angular velocity in rad/s, shape ``(N,)`` (magnitude) or ``(N, 3)`` (vectors).
    imu_timestamps:
        1D timestamps in seconds for IMU gyroscope samples.
    imu_gyro:
        IMU gyroscope angular velocity in rad/s, shape ``(M, 3)`` or ``(M,)``.
    max_offset_s:
        Maximum absolute lag to search (seconds) around the aligned origin.
    resample_hz:
        Uniform grid rate (Hz) used for FFT cross-correlation (default 200 Hz -> 5 ms grid,
        refined via parabolic interpolation to <1 ms).
    smooth_sigma_s:
        Gaussian smoothing sigma in seconds applied before correlation.
    min_overlap_s:
        Minimum overlapping duration required for a valid lag estimate.
    min_correlation:
        Minimum peak NCC threshold to mark ``reliable=True``.
    estimate_drift:
        When True, estimates linear clock drift ``drift`` (s/s) via windowed local offsets.
    num_drift_windows:
        Number of overlapping windows used when ``estimate_drift=True``.
    """
    t_vis_raw = np.asarray(visual_timestamps, dtype=np.float64).reshape(-1)
    t_imu_raw = np.asarray(imu_timestamps, dtype=np.float64).reshape(-1)
    v_mag_raw = _to_magnitude(np.asarray(visual_ang_vel, dtype=np.float64), "visual_ang_vel")
    g_mag_raw = _to_magnitude(np.asarray(imu_gyro, dtype=np.float64), "imu_gyro")

    if len(t_vis_raw) != len(v_mag_raw):
        raise ValueError(f"visual_timestamps ({len(t_vis_raw)}) and visual_ang_vel ({len(v_mag_raw)}) length mismatch")
    if len(t_imu_raw) != len(g_mag_raw):
        raise ValueError(f"imu_timestamps ({len(t_imu_raw)}) and imu_gyro ({len(g_mag_raw)}) length mismatch")
    if len(t_vis_raw) < 4 or len(t_imu_raw) < 4:
        raise ValueError("Need at least 4 visual and 4 IMU samples to estimate time offset")

    t_vis, v_mag = _sort_and_dedup(t_vis_raw, v_mag_raw)
    t_imu, g_mag = _sort_and_dedup(t_imu_raw, g_mag_raw)
    t_ref_s = float(t_imu[0])

    vis_span = float(t_vis[-1] - t_vis[0])
    imu_span = float(t_imu[-1] - t_imu[0])
    if vis_span <= 0.0 or imu_span <= 0.0:
        return TimeSyncResult(
            offset_s=0.0,
            t_ref_s=t_ref_s,
            resample_hz=resample_hz,
            note="Degenerate zero-duration timestamps",
        )

    # Check whether signals lack rotational excitation
    if float(np.std(v_mag)) < 1e-6 or float(np.std(g_mag)) < 1e-6:
        return TimeSyncResult(
            offset_s=0.0,
            t_ref_s=t_ref_s,
            resample_hz=resample_hz,
            note="Insufficient rotational excitation (constant angular velocity)",
        )

    # Handle disjoint clock epochs (e.g., video ptsUs from 0s vs monotonic/wall IMU seconds)
    direct_overlap = min(float(t_vis[-1]), float(t_imu[-1])) - max(float(t_vis[0]), float(t_imu[0]))
    if direct_overlap + max_offset_s >= min(min_overlap_s, 0.5 * min(vis_span, imu_span)):
        coarse_shift = 0.0
    else:
        coarse_shift = float(t_vis[0] - t_imu[0])

    t_imu_coarse = t_imu + coarse_shift
    eff_min_overlap = min(min_overlap_s, 0.5 * min(vis_span, imu_span))

    delta_s, peak_corr, snr, overlap_s = _correlate_interval(
        t_vis,
        v_mag,
        t_imu_coarse,
        g_mag,
        max_offset_s=max_offset_s,
        resample_hz=resample_hz,
        smooth_sigma_s=smooth_sigma_s,
        min_overlap_s=eff_min_overlap,
    )
    global_offset = coarse_shift + delta_s

    drift = 0.0
    final_offset = global_offset
    window_offsets: list[dict[str, float]] = []

    if estimate_drift and overlap_s >= max(2.5, 2.0 * eff_min_overlap):
        t_imu_aligned = t_imu + global_offset
        ov_start = max(float(t_vis[0]), float(t_imu_aligned[0]))
        ov_end = min(float(t_vis[-1]), float(t_imu_aligned[-1]))
        ov_len = ov_end - ov_start

        n_win = max(3, int(num_drift_windows))
        win_len = max(1.5, ov_len * 0.35)
        if ov_len > win_len * 1.15:
            centers = np.linspace(ov_start + 0.5 * win_len, ov_end - 0.5 * win_len, n_win)
            local_max = min(0.25, 0.2 * win_len)
            xs: list[float] = []
            ys: list[float] = []
            ws: list[float] = []

            for c_vis in centers:
                w0 = float(c_vis - 0.5 * win_len)
                w1 = float(c_vis + 0.5 * win_len)
                v_sel = (t_vis >= w0) & (t_vis <= w1)
                g_sel = (t_imu_aligned >= w0 - local_max) & (t_imu_aligned <= w1 + local_max)
                if int(np.sum(v_sel)) < 8 or int(np.sum(g_sel)) < 8:
                    continue
                if float(np.std(v_mag[v_sel])) < 1e-5 or float(np.std(g_mag[g_sel])) < 1e-5:
                    continue

                w_delta, w_corr, _w_snr, _w_ov = _correlate_interval(
                    t_vis[v_sel],
                    v_mag[v_sel],
                    t_imu_aligned[g_sel],
                    g_mag[g_sel],
                    max_offset_s=local_max,
                    resample_hz=resample_hz,
                    smooth_sigma_s=smooth_sigma_s,
                    min_overlap_s=min(0.8, 0.4 * win_len),
                )
                # Energy-weighted timestamp centroid inside the window prevents bias from uneven peak placement
                v_win = v_mag[v_sel]
                t_win = t_vis[v_sel]
                energy = (v_win - float(np.mean(v_win))) ** 2
                energy_sum = float(np.sum(energy))
                t_vis_centroid = (
                    float(np.sum(t_win * energy) / energy_sum) if energy_sum > 1e-12 else float(c_vis)
                )
                t_imu_center = t_vis_centroid - global_offset
                total_w_offset = global_offset + w_delta
                window_offsets.append(
                    {
                        "t_imu_s": round(t_imu_center, 6),
                        "offset_s": round(total_w_offset, 6),
                        "correlation": round(w_corr, 4),
                    }
                )
                if w_corr >= min_correlation:
                    xs.append(t_imu_center - t_ref_s)
                    ys.append(total_w_offset)
                    ws.append(w_corr * w_corr)

            if len(xs) >= 2:
                x_arr = np.asarray(xs, dtype=np.float64)
                y_arr = np.asarray(ys, dtype=np.float64)
                w_arr = np.asarray(ws, dtype=np.float64)
                w_sum = float(np.sum(w_arr))
                x_mean = float(np.sum(w_arr * x_arr) / w_sum)
                y_mean = float(np.sum(w_arr * y_arr) / w_sum)
                denom = float(np.sum(w_arr * (x_arr - x_mean) ** 2))
                if denom > 1e-9:
                    drift = float(np.sum(w_arr * (x_arr - x_mean) * (y_arr - y_mean)) / denom)
                    final_offset = y_mean - drift * x_mean

    reliable = bool(peak_corr >= min_correlation and overlap_s >= eff_min_overlap)
    return TimeSyncResult(
        offset_s=float(final_offset),
        drift=float(drift),
        t_ref_s=t_ref_s,
        correlation=float(peak_corr),
        snr=float(snr),
        reliable=reliable,
        resample_hz=float(resample_hz),
        overlap_s=float(overlap_s),
        window_offsets=window_offsets,
    )


def _so3_log(R: np.ndarray) -> np.ndarray:
    """Logarithm map SO(3) -> R^3 rotation vector (radians)."""
    trace = float(np.trace(R))
    cos_theta = max(-1.0, min(1.0, 0.5 * (trace - 1.0)))
    theta = math.acos(cos_theta)
    skew = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    if theta < 1e-6:
        return 0.5 * skew
    if abs(math.pi - theta) < 1e-4:
        # Near 180 deg fallback via diagonal
        diag = np.maximum(0.0, 0.5 * (np.diag(R) + 1.0))
        axis = np.sqrt(diag)
        return axis * theta
    return (theta / (2.0 * math.sin(theta))) * skew


def angular_velocity_from_poses(
    timestamps_s: np.ndarray | list[float],
    poses_or_rotations: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute midpoint timestamps and camera-frame angular velocity vectors (rad/s) from poses.

    Parameters
    ----------
    timestamps_s:
        1D timestamps in seconds, length ``N``.
    poses_or_rotations:
        Array of shape ``(N, 4, 4)`` (``T_world_cam``) or ``(N, 3, 3)`` (``R_world_cam``).

    Returns
    -------
    mid_timestamps_s:
        Shape ``(N - 1,)`` midpoint timestamps in seconds.
    ang_vel_rad_s:
        Shape ``(N - 1, 3)`` angular velocity vectors in the camera frame (rad/s).
    """
    ts = np.asarray(timestamps_s, dtype=np.float64).reshape(-1)
    arr = np.asarray(poses_or_rotations, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] != len(ts):
        raise ValueError(f"Expected poses shape ({len(ts)}, 4, 4) or ({len(ts)}, 3, 3), got {arr.shape}")
    if arr.shape[1:] == (4, 4):
        rots = arr[:, :3, :3]
    elif arr.shape[1:] == (3, 3):
        rots = arr
    else:
        raise ValueError(f"Unsupported matrix shape {arr.shape[1:]}")
    if len(ts) < 2:
        raise ValueError("Need at least 2 poses to differentiate angular velocity")

    mid_ts: list[float] = []
    omegas: list[np.ndarray] = []
    for i in range(len(ts) - 1):
        dt = float(ts[i + 1] - ts[i])
        if dt <= 1e-9:
            continue
        R_rel = rots[i].T @ rots[i + 1]
        rotvec = _so3_log(R_rel)
        mid_ts.append(0.5 * (float(ts[i]) + float(ts[i + 1])))
        omegas.append(rotvec / dt)

    if not mid_ts:
        return np.empty(0, dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    return np.asarray(mid_ts, dtype=np.float64), np.stack(omegas, axis=0)


def load_imu_gyro_from_jsonl(jsonl_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load ``(timestamps_s, gyro_rad_s)`` from a VDK ``glasses_motion.jsonl`` or ``band_motion.jsonl`` file."""
    path = Path(jsonl_path)
    ts_list: list[float] = []
    gyro_list: list[list[float]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            gyro = row.get("gyroscope")
            if not isinstance(gyro, dict):
                continue
            t_raw = row.get("time")
            if t_raw is None:
                continue
            # VDK MotionSample.time is nanoseconds
            ts_list.append(float(t_raw) * 1e-9)
            gyro_list.append([float(gyro["x"]), float(gyro["y"]), float(gyro["z"])])
    if not ts_list:
        return np.empty(0, dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    return np.asarray(ts_list, dtype=np.float64), np.asarray(gyro_list, dtype=np.float64)
