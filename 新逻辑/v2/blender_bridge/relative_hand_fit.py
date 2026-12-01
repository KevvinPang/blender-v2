"""Fit body-relative hand targets while preserving the captured arm pose."""

import sys

import numpy as np
from body_hand_targets import map_hand
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def expanded_segments(qualified, padding, minimum_length):
    """Add smooth entry/exit spans and bridge only nearby supported spans."""
    qualified = np.asarray(qualified, dtype=bool)
    supported = np.flatnonzero(np.diff(np.r_[False, qualified, False])).reshape(-1, 2)
    expanded = np.zeros(len(qualified), dtype=bool)
    for start, end in supported:
        if end - start < minimum_length:
            continue
        expanded[max(0, start - padding) : min(len(qualified), end + padding)] = True
    return np.flatnonzero(np.diff(np.r_[False, expanded, False])).reshape(-1, 2)


def solve(
    p, K, face_points, landmarks, raw, face_valid, size, fps, body_uv, body_points
):
    factor = 1280.0 / size[1]
    size = size * factor
    K = K.copy()
    K[:, :2, :] *= factor
    raw = raw * size
    landmarks = landmarks * size
    rate = fps / 30.0

    def project(x):
        return (
            x[:, :, :2] / x[:, :, 2:] * K[:, None, [0, 1], [0, 1]] + K[:, None, :2, 2]
        )

    def unit(v):
        return v / max(np.linalg.norm(v), 1e-9)

    def between(a, b):
        a, b = unit(a), unit(b)
        axis = np.cross(a, b)
        return Rotation.from_rotvec(
            unit(axis) * np.arctan2(np.linalg.norm(axis), a @ b)
        ).as_matrix()

    def pose(x, chain):
        clavicle, arm, elbow, wrist = chain[:4]
        upper, lower = np.linalg.norm(elbow - arm), np.linalg.norm(wrist - elbow)
        bend = np.arccos(np.clip(unit(elbow - arm) @ unit(wrist - elbow), -1, 1))
        shoulder = (
            Rotation.from_rotvec([x[0], x[1], 0]).apply(arm - clavicle) + clavicle
        )
        direction = Rotation.from_rotvec(x[2:5]).apply(unit(wrist - arm))
        reach = np.sqrt(upper**2 + lower**2 + 2 * upper * lower * np.cos(bend + x[5]))
        goal = shoulder + direction * reach
        return (
            Rotation.from_rotvec(x[6:]).apply(chain[3:] - wrist) + goal,
            shoulder,
            goal,
        )

    target, valid = map_hand(
        raw,
        landmarks,
        project(face_points),
        face_valid,
        body_uv * factor,
        project(body_points),
        size,
        rate,
    )
    qual = valid & ((raw >= 0) & (raw <= size)).all(2).any(1)
    turn = np.tile(np.eye(3), (len(p), 4, 1, 1))
    active = np.zeros(len(p), bool)
    fade = max(1, round(8 * rate))
    segments = expanded_segments(qual, fade, max(2, round(4 * rate)))
    for start, end in segments:
        print("segment", start + 1, end, flush=True)
        params = []
        prior = np.zeros(9)
        for t in range(start, end):
            if not qual[t]:
                params.append(np.full(9, np.nan))
                continue
            c, a, e, w = p[t, :4]
            flex = np.arccos(np.clip(unit(e - a) @ unit(w - e), -1, 1))

            weight = np.ones(21) * 0.65
            weight[[0, 5, 8, 9, 17]] = [1.8, 1.6, 3.3, 1.3, 1.3]
            weight *= np.where(((raw[t] >= 0) & (raw[t] <= size)).all(1), 1, 0.25)

            def residual(x, frame=t, point_weight=weight, previous=prior):
                hp, _, _ = pose(x, p[frame])
                pix = (
                    hp[:, :2]
                    / np.maximum(0.045, hp[:, 2:])
                    * K[frame, [0, 1], [0, 1]]
                    + K[frame, :2, 2]
                )
                return np.r_[
                    ((pix - target[frame]) * point_weight[:, None]).ravel(),
                    x * np.array([44, 44, 12, 12, 12, 42, 24, 24, 24]),
                    (x - previous) * 60,
                ]

            lo = np.array(
                [
                    -0.35,
                    -0.35,
                    -1.15,
                    -1.15,
                    -1.15,
                    max(-0.32, 0.35 - flex),
                    -0.65,
                    -0.65,
                    -0.65,
                ]
            )
            hi = np.array(
                [0.35, 0.35, 1.15, 1.15, 1.15, min(0.32, 2.68 - flex), 0.65, 0.65, 0.65]
            )
            if hi[5] <= lo[5]:
                lo[5], hi[5] = -0.02, 0.02
            result = least_squares(
                residual, np.clip(prior, lo, hi), bounds=(lo, hi), max_nfev=45
            )
            prior = result.x
            params.append(prior)
        params = np.array(params)
        supported = np.flatnonzero(np.isfinite(params[:, 0]))
        for j in range(params.shape[1]):
            params[:, j] = np.interp(
                np.arange(len(params)), supported, params[supported, j]
            )
        params = gaussian_filter1d(params, 1.5 * rate, axis=0, mode="nearest")
        for t, x in zip(range(start, end), params):
            # Ease corrections outside supported spans. Keep the full fit while
            # the hand is visible, including its final observed frames.
            lead = t - start if start else fade
            tail = end - 1 - t if end < len(p) else fade
            f = np.clip(min(lead, tail) / fade, 0, 1)
            x = x * f * f * (3 - 2 * f)
            if not f:
                continue
            c, a, e, w = p[t, :4]
            u, v = np.linalg.norm(e - a), np.linalg.norm(w - e)
            _, sh, goal = pose(x, p[t])
            pole = unit(e - a - unit(w - a) * (unit(w - a) @ (e - a)))
            pole = between(w - a, goal - sh) @ pole
            direct = unit(goal - sh)
            dist = np.linalg.norm(goal - sh)
            along = (u * u - v * v + dist * dist) / (2 * dist)
            el = sh + along * direct + np.sqrt(max(0, u * u - along * along)) * pole
            turn[t] = [
                between(a - c, sh - c),
                between(e - a, el - sh),
                between(w - e, goal - el),
                Rotation.from_rotvec(x[6:]).as_matrix(),
            ]
            active[t] = True

    return active, turn


if __name__ == "__main__":
    with np.load(sys.argv[1]) as inputs:
        active, turn = solve(**dict(inputs))
    np.savez(sys.argv[2], active=active, turn=turn)
