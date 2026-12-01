"""Map observed hands between bodies in image coordinates."""

import numpy as np
from scipy.ndimage import median_filter


def smoothstep(value):
    t = np.clip(value, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def segment_map(points, start, end, new_start, new_end):
    """Carry the offsets along and across an anatomical segment to the rig."""
    direction = end - start
    normal = np.column_stack((-direction[:, 1], direction[:, 0]))
    offset = points - start[:, None]
    squared = np.sum(direction**2, axis=1)
    denom = np.maximum(squared, 1.0)[:, None]
    along = np.sum(offset * direction[:, None], axis=2) / denom
    across = np.sum(offset * normal[:, None], axis=2) / denom
    axis = new_end - new_start
    perpendicular = np.column_stack((-axis[:, 1], axis[:, 0]))
    mapped = (
        new_start[:, None]
        + along[..., None] * axis[:, None]
        + across[..., None] * perpendicular[:, None]
    )
    usable = (squared > 16) & np.isfinite(mapped).all(axis=(1, 2))
    return mapped, usable


def map_hand(raw, face, rig_face, face_valid, body, rig_body, size, rate):
    """All arrays are in video pixels; body pairs are shoulders, hips, knees and ankles."""
    source_eye = face[:, [468, 473]].mean(1)
    dest_eye = rig_face[:, :2].mean(1)
    source_height = face[:, [13, 14], 1].mean(1) - source_eye[:, 1]
    source_width = np.linalg.norm(face[:, 468] - face[:, 473], axis=1)
    face_scale = np.column_stack(
        (
            np.linalg.norm(rig_face[:, 0] - rig_face[:, 1], axis=1)
            / np.maximum(source_width, 1.0),
            (rig_face[:, 3, 1] - dest_eye[:, 1]) / np.maximum(source_height, 1.0),
        )
    )
    face_scale = median_filter(face_scale, size=(2 * round(3 * rate) + 1, 1))
    face_target = dest_eye[:, None] + (raw - source_eye[:, None]) * face_scale[:, None]
    has_face = (
        face_valid
        & (source_width > 4)
        & (source_height > 4)
        & (face_scale > 0).all(1)
        & np.isfinite(face_target).all((1, 2))
    )

    # In the close-up, preserve the palm's measured offset from the shoulder line
    # in shoulder-width units, as in the earlier near-body retargeter.
    target, has_body = segment_map(
        raw, body[:, 0], body[:, 1], rig_body[:, 0], rig_body[:, 1]
    )
    palm = raw[:, [0, 5, 9, 13, 17]].mean(1)
    shoulders = body[:, :2].mean(1)
    width = np.linalg.norm(body[:, 0] - body[:, 1], axis=1)
    visible = np.isfinite(body).all(2) & (body >= 0).all(2) & (body <= size).all(2)
    # Along the legs, vary the reference side continuously as the palm crosses
    # the midline. This avoids a target change on the nearest-leg boundary.
    for level in (1, 2, 3):
        lower = slice(2 * level, 2 * level + 2)
        upper = slice(2 * level - 2, 2 * level)
        cross = body[:, lower.start + 1] - body[:, lower.start]
        lateral = np.sum((palm - body[:, lower.start]) * cross, axis=1)
        blend = (
            smoothstep(lateral / np.maximum(1.0, np.sum(cross**2, axis=1)))
            if level > 1
            else np.full(len(body), 0.5)
        )
        weights = np.column_stack((1 - blend, blend))

        def midpoint(pair, point_weights=weights):
            return np.einsum("ts,tsc->tc", point_weights, pair)

        above, below = midpoint(body[:, upper]), midpoint(body[:, lower])
        mapped, usable = segment_map(
            raw,
            above,
            below,
            midpoint(rig_body[:, upper]),
            midpoint(rig_body[:, lower]),
        )
        axis = below - above
        fraction = np.sum((palm - above) * axis, axis=1) / np.maximum(
            1.0, np.sum(axis**2, axis=1)
        )
        if level == 1:
            hip = body[:, lower]
            hip_span = np.linalg.norm(hip[:, 0] - hip[:, 1], axis=1)
            hip_center = hip.mean(1)
            support = (
                np.isfinite(hip).all((1, 2))
                & (hip_span < width * 0.9)
                & (hip_center[:, 0] > -0.4 * size[0])
                & (hip_center[:, 0] < 1.4 * size[0])
                & (hip_center[:, 1] > -0.2 * size[1])
                & (hip_center[:, 1] < 1.8 * size[1])
            )
        else:
            support = np.all(visible[:, lower] | (weights < 0.01), axis=1)
        if level > 1:
            support &= np.all(visible[:, upper] | (weights < 0.01), axis=1)
        start, span = (0.08, 0.30) if level == 1 else (0.15, 0.7)
        weight = np.where(usable & support, smoothstep((fraction - start) / span), 0.0)[
            :, None, None
        ]
        target = np.where(weight > 0, target + (mapped - target) * weight, target)
    # When the fingertips reach the face, retain their height relative to the eyes.
    towards_head = source_eye - shoulders
    denom = np.maximum(1.0, np.sum(towards_head**2, axis=1))
    height = (
        np.max(
            np.sum((raw - shoulders[:, None]) * towards_head[:, None], axis=2), axis=1
        )
        / denom
    )
    face_weight = smoothstep((height - 0.12) / 0.40)
    has_body &= (width > 8) & np.isfinite(target).all((1, 2))
    face_weight = np.where(has_face, np.where(has_body, face_weight, 1.0), 0.0)
    combined = np.where(has_body[:, None, None], target, face_target)
    combined = np.where(
        face_weight[:, None, None] > 0,
        combined + (face_target - combined) * face_weight[:, None, None],
        combined,
    )
    return combined, has_body | has_face
