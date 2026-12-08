"""Fit body-relative hand targets while preserving the captured arm pose."""

import sys

import numpy as np
from body_hand_targets import map_hand
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


PALM = np.array([0, 5, 9, 13, 17])


def torso_depth_reference(raw, size, body_uv, body_points, hand):
    """Use observed palms inside the shoulder/hip region with a clear depth lead."""
    left, right = body_uv[:, 0], body_uv[:, 1]
    shoulders = (left + right) * 0.5
    across = left - right
    down = body_uv[:, 2:4].mean(axis=1) - shoulders
    palm = raw[:, PALM]
    offset = palm.mean(axis=1) - shoulders

    def cross(a, b):
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    area = cross(across, down)
    span = np.linalg.norm(across, axis=1)
    length = np.linalg.norm(down, axis=1)
    usable = (span > 8) & (length > 8) & (abs(area) > 0.4 * span * length)
    denom = np.where(usable, area, np.nan)
    lateral = cross(offset, down) / denom
    height = cross(across, offset) / denom
    visible = ((palm >= 0) & (palm <= size)).all(axis=2).sum(axis=1) >= 3
    axis = body_points[:, 0] - body_points[:, 1]
    width = np.linalg.norm(axis, axis=1)
    center = body_points[:, :2, 2].mean(axis=1)
    hip_depth = body_points[:, 2:4, 2].mean(axis=1)
    depth = center + lateral * axis[:, 2] + height * (hip_depth - center)
    supported = (
        visible & (abs(lateral) < 0.48) & (height >= 0) & (height <= 0.85)
        & (width > 1e-6) & (abs(axis[:, 2]) < 0.65 * width)
        & (hand[:, PALM, 2].mean(axis=1) < depth - 0.15 * width)
    )
    return np.where(supported, depth, np.nan)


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


def preserve_arm_depth(chain, rotations, source):
    """Keep an observed wrist on its corroborated side of the shoulder after the image fit."""
    clavicle, arm, elbow, wrist = chain[:4]
    upper, lower = np.linalg.norm(np.diff(chain[1:4], axis=0), axis=1)
    source_lengths = np.linalg.norm(np.diff(source, axis=0), axis=1)
    if min(upper, lower, *source_lengths) < 1e-6:
        return
    reach = upper + lower
    source_delta = (source[2, 2] - source[0, 2]) * reach / source_lengths.sum()
    reference = wrist[2] - arm[2]
    sign = np.sign(reference)
    # Both the source skeleton and the pre-fit rig must resolve the depth ambiguity.
    lead = min(sign * source_delta, abs(reference))
    if lead < 0.10 * reach:
        return
    shoulder = clavicle + rotations[0] @ (arm - clavicle)
    mid = shoulder + rotations[1] @ (elbow - arm)
    goal = mid + rotations[2] @ (wrist - elbow)
    fitted_depth = sign * (goal[2] - shoulder[2])
    if fitted_depth >= abs(source_delta) - 0.10 * reach or goal[2] < 1e-5:
        return
    # Preserve the fitted wrist pixel. Intersect its camera ray with the
    # reachable arm sphere before choosing a depth, keeping both bone lengths.
    ray = goal / np.linalg.norm(goal)
    along = ray @ shoulder
    lateral = np.linalg.norm(shoulder - along * ray)
    if lateral >= reach:
        return
    extent = np.sqrt(reach**2 - lateral**2)
    # Recover the source bend on this rig. Of the two ray intersections,
    # choose the one on the observed side of the shoulder.
    source_segments = np.diff(source, axis=0) / source_lengths[:, None]
    cos_bend = np.clip(source_segments[0] @ source_segments[1], -1., 1.)
    bend_reach_sq = upper**2 + lower**2 + 2 * upper * lower * cos_bend
    bend_z = (along + sign * np.sqrt(max(0., bend_reach_sq - lateral**2))) * ray[2]
    desired = (source_delta + bend_z - shoulder[2]) * 0.5
    depth = shoulder[2] + sign * max(lead, sign * desired)
    target = ray * np.clip(depth / ray[2], max(1e-5, along - extent), along + extent)
    vector = target - shoulder
    distance = np.linalg.norm(vector)
    if distance < 1e-8:
        return
    direction = vector / distance
    distance = np.clip(distance, abs(upper - lower) + 1e-7, reach - 1e-7)
    target = shoulder + distance * direction
    along = (upper**2 - lower**2 + distance**2) / (2 * distance)
    radius = np.sqrt(max(0., upper**2 - along**2))
    # Recover the existing bend plane progressively as depth correction grows.
    weight = np.clip((sign * (depth - shoulder[2]) - fitted_depth) / lead, 0., 1.)
    # Map the measured upper-arm direction into the target's camera axes.
    # It identifies the downward bend for a raised wrist when the elbow is
    # cropped and the image fit has selected the upward/backward bend.
    source_upper = (source[1] - source[0]) * (upper / source_lengths[0])
    hint = (1 - weight) * (mid - shoulder) + weight * source_upper
    pole = hint - direction * (direction @ hint)
    if np.linalg.norm(pole) < 1e-7:
        return
    middle = shoulder + along * direction + radius * pole / np.linalg.norm(pole)
    for joint, before, after in ((1, mid - shoulder, middle - shoulder),
                                 (2, goal - mid, target - middle)):
        axis = np.cross(before, after)
        length = np.linalg.norm(axis)
        if length > 1e-10:
            turn = Rotation.from_rotvec(axis * (np.arctan2(length, before @ after) / length))
            rotations[joint] = turn.as_matrix() @ rotations[joint]
        elif before @ after < 0:
            # An exactly opposite segment needs a half-turn around its bend-plane normal.
            normal = np.cross(direction, pole)
            rotations[joint] = Rotation.from_rotvec(np.pi * normal / np.linalg.norm(normal)).as_matrix() @ rotations[joint]


def preserve_palm_direction(points, rotation, observed):
    """Limit image-fit wrist rotation when it worsens the measured 3-D palm axes."""
    ids = [0, 5, 9, 17]
    if not np.isfinite(observed[ids]).all():
        return rotation
    def axes(hand):
        vectors = np.array([hand[9] - hand[0], hand[5] - hand[17]])
        return vectors / np.maximum(1e-9, np.linalg.norm(vectors, axis=1, keepdims=True))
    original, measured = axes(points), axes(observed)
    def error(directions):
        return np.mean(np.arccos(np.clip(np.sum(directions * measured, axis=1), -1., 1.)))
    before = error(original)
    after = error(original @ rotation.T)
    if after <= max(before, np.radians(15)) or before > np.radians(35):
        return rotation
    fraction = np.clip((np.radians(15) - before) / max(after - before, 1e-8), 0., 1.)
    return Rotation.from_rotvec(Rotation.from_matrix(rotation).as_rotvec() * fraction).as_matrix()


def solve(
    p, K, face_points, landmarks, raw, face_valid, size, fps, body_uv, body_points,
    source_arm=None, source_wrist_uv=None, hand_world=None,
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
    depth_supported = np.zeros(len(p), dtype=bool)
    if source_arm is not None and source_wrist_uv is not None:
        # The body and detailed hand detectors must identify the same wrist.
        span = np.linalg.norm(body_uv[:, 0] - body_uv[:, 1], axis=1) * factor
        error = np.linalg.norm(raw[:, 0] - source_wrist_uv * factor, axis=1)
        depth_supported = qual & np.isfinite(source_arm).all(axis=(1, 2)) & (error < 0.25 * span)
    torso_depth = torso_depth_reference(raw, size, body_uv * factor, body_points, p[:, 3:])
    turn = np.tile(np.eye(3), (len(p), 4, 1, 1))
    active = np.zeros(len(p), bool)
    fade = max(1, round(8 * rate))
    segments = expanded_segments(qual, fade, max(2, round(4 * rate)))
    for start, end in segments:
        print("segment", start + 1, end, flush=True)
        params = []
        prior = np.zeros(9)
        contact_prior = None
        for t in range(start, end):
            if not qual[t]:
                params.append(np.full(9, np.nan))
                contact_prior = None
                continue
            c, a, e, w = p[t, :4]
            flex = np.arccos(np.clip(unit(e - a) @ unit(w - e), -1, 1))

            weight = np.ones(21) * 0.65
            weight[[0, 5, 8, 9, 17]] = [1.8, 1.6, 3.3, 1.3, 1.3]
            weight *= np.where(((raw[t] >= 0) & (raw[t] <= size)).all(1), 1, 0.25)

            def residual(x, frame=t, point_weight=weight, previous=prior, depth_scale=None):
                hp, _, _ = pose(x, p[frame])
                pix = (
                    hp[:, :2]
                    / np.maximum(0.045, hp[:, 2:])
                    * K[frame, [0, 1], [0, 1]]
                    + K[frame, :2, 2]
                )
                errors = np.r_[
                    ((pix - target[frame]) * point_weight[:, None]).ravel(),
                    x * np.array([44, 44, 12, 12, 12, 42, 24, 24, 24]),
                    (x - previous) * 60,
                ]
                if depth_scale is None:
                    return errors
                depth_error = hp[PALM, 2] - p[frame, 3 + PALM, 2]
                return np.r_[errors, depth_scale * depth_error]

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
            fitted_hand = pose(prior, p[t])[0]
            if fitted_hand[PALM, 2].mean() > torso_depth[t]:
                # The image fit crossed the torso. Recover the measured front
                # depth while allowing the elbow to bend to reach the same pixels.
                seed = np.zeros(9) if contact_prior is None else contact_prior
                lo[5], hi[5] = 0.10 - flex, 2.82 - flex
                depth_scale = 3.0 * K[t, 1, 1] / max(w[2], 0.045)

                def contact_residual(x):
                    return residual(x, previous=seed, depth_scale=depth_scale)

                contact_prior = least_squares(
                    contact_residual, np.clip(seed, lo, hi), bounds=(lo, hi), max_nfev=45
                ).x
                params.append(contact_prior)
            else:
                contact_prior = None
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
            if depth_supported[t]:
                preserve_arm_depth(p[t], turn[t], source_arm[t])
            if qual[t] and hand_world is not None:
                turn[t, 3] = preserve_palm_direction(p[t, 3:], turn[t, 3], hand_world[t])
            active[t] = True

    return active, turn


if __name__ == "__main__":
    with np.load(sys.argv[1]) as inputs:
        active, turn = solve(**dict(inputs))
    np.savez(sys.argv[2], active=active, turn=turn)
