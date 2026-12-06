"""Transfer observed gaze relative to the source lens to one shared target.

Calibrate from a labelled frame or sustained binocular evidence near the lens.
Without contact evidence, retain the absolute eye measurement.
"""
import numpy as np
from mathutils import Vector,Quaternion


def angles(direction):
    d=np.asarray(direction,dtype=float)
    return np.array([np.arctan2(d[0],d[2]),np.arctan2(d[1],np.hypot(d[0],d[2]))])


def direction_from_angles(value):
    yaw,pitch=value
    return np.array([np.sin(yaw)*np.cos(pitch),np.sin(pitch),np.cos(yaw)*np.cos(pitch)])


def calibrated_offsets(directions,lens_rays,valid,reference):
    if reference<0 or reference>=len(valid) or not valid[reference]:
        raise ValueError('The labelled lens-contact frame has no reliable eye observation')
    relative=np.full((len(valid),2),np.nan)
    for t in np.flatnonzero(valid):
        delta=angles(directions[t])-angles(lens_rays[t])
        relative[t]=np.arctan2(np.sin(delta),np.cos(delta))
    bias=relative[reference].copy()
    # A constant side glance after calibration stays a constant side glance.
    result=relative-bias
    result=np.arctan2(np.sin(result),np.cos(result))
    return result,bias


def source_track(face,K,width,height,reference=None):
    T = len(face['valid'])
    measurements = np.full((T, 2, 2), np.nan)
    roll = np.zeros(T)
    face_angle = np.full(T, np.nan)
    head_turn = np.zeros(T)
    head_error = np.zeros((T, 2))
    landmarks = face.get('landmarks')
    has_iris = landmarks is not None and landmarks.shape[1] >= 478
    for t in np.flatnonzero(face['valid'] & has_iris):
        pixels = face['landmarks'][t, :, :2] * [width, height]
        shapes = face['shapes'][t]
        across = pixels[[362, 263]].mean(0) - pixels[[33, 133]].mean(0)
        if np.isfinite(across).all():
            roll[t] = np.arctan2(-across[1], across[0])
        # Compare the face normal to the original optical centre for confidence.
        # Near frontal poses keep the existing eye-only motion transfer.
        midpoint = pixels[[33, 133, 362, 263]].mean(0)
        lens = np.array([(K[t, 0, 2] - midpoint[0]) / K[t, 0, 0],
                         (midpoint[1] - K[t, 1, 2]) / K[t, 1, 1], 1.])
        normal = np.asarray(face['rotations'][t] @ Vector((0, 0, 1)))
        if np.isfinite(lens).all() and np.isfinite(normal).all():
            head_turn[t] = np.arccos(np.clip(normal[2], -1, 1))
            head_error[t] = angles(normal) - angles(lens)
            face_angle[t] = np.arccos(np.clip(normal @ lens / np.linalg.norm(lens), -1, 1))
        for side, (name, iris, inner, outer, upper, lower) in enumerate((
                ('Right', 468, 33, 133, 159, 145),
                ('Left', 473, 362, 263, 386, 374))):
            if shapes.get('eyeBlink' + name, 1) > .65:
                continue
            centre = pixels[iris:iris + 5].mean(0)
            horizontal = pixels[outer] - pixels[inner]
            vertical = pixels[lower] - pixels[upper]
            span = np.linalg.norm(horizontal)
            opening = np.linalg.norm(vertical)
            if span < 10 or opening < max(1., .08 * span):
                continue
            x = np.dot(centre - pixels[inner], horizontal) / span**2
            y = np.dot(centre - pixels[upper], vertical) / opening**2
            if -.1 < x < 1.1 and -.2 < y < 1.2:
                measurements[t, side] = np.radians([32 * (x - .5), -26 * (y - .5)])

    seen = np.isfinite(measurements).all(axis=2)
    paired = seen.all(axis=1)
    agreement = np.linalg.norm(measurements[:, 0] - measurements[:, 1], axis=1)
    paired &= agreement < np.radians(12)
    requested = reference
    manual = (reference is not None and 0 <= reference < T and seen[reference].any()
              and (not seen[reference].all() or paired[reference]))
    if manual:
        baseline = measurements[reference].copy()
        calibration = 'manual'
    else:
        # Absolute gates keep a sustained side glance from becoming neutral
        # merely because it was the most frequent direction in the take.
        avg = measurements.mean(axis=1)
        magnitude = np.linalg.norm(avg, axis=1)
        candidate = (paired & (agreement < np.radians(5)) &
                     (face_angle < np.radians(16)) & (magnitude < np.radians(2.5)) &
                     (np.linalg.norm(measurements, axis=2).max(axis=1) < np.radians(4)))
        windows = np.flatnonzero(candidate[:-2] & candidate[1:-1] & candidate[2:])
        if len(windows):
            samples = np.unique((windows[:, None] + np.arange(3)).ravel())
            baseline = np.median(measurements[samples], axis=0)
            reference = int(samples[np.argmin(np.linalg.norm(
                measurements[samples] - baseline, axis=(1, 2)))])
            calibration = 'auto_binocular'
        else:
            baseline = np.zeros((2, 2))
            reference = None
            calibration = 'absolute_iris' if seen.any() else 'unobserved'
    # A wink at calibration can leave one eye without its own neutral point.
    # Estimate the inter-eye difference only from simultaneous observations.
    if manual and not seen[reference].all() and paired.any():
        missing = int(np.flatnonzero(~seen[reference])[0])
        baseline[missing] = baseline[1-missing] + np.median(
            measurements[paired, missing] - measurements[paired, 1-missing], axis=0)
    bias = np.nanmean(baseline, axis=0)
    deltas = measurements - baseline
    usable = np.isfinite(deltas).all(axis=2)
    valid = usable.any(axis=1) & (~seen.all(axis=1) | paired)
    local = np.nansum(deltas, axis=1) / np.maximum(usable.sum(axis=1), 1)[:, None]
    # Rotate only the measured eye movement into the image axes. Rolling,
    # translating or scaling the whole face cannot create gaze from zero.
    c, s = np.cos(roll), np.sin(roll)
    offsets = np.column_stack((c*local[:, 0] - s*local[:, 1],
                               s*local[:, 0] + c*local[:, 1]))
    if not manual:
        # At a pronounced head turn the eye-in-socket angle alone cannot
        # represent camera-space gaze. Blend the head contribution in smoothly.
        weight = np.clip((np.minimum(np.nan_to_num(face_angle), head_turn) - np.radians(20)) / np.radians(25), 0, 1)
        weight = weight**2 * (3 - 2*weight)
        offsets += weight[:, None] * head_error
    magnitude = np.linalg.norm(offsets, axis=1)
    # Unknown includes blinks, monocular evidence and borderline angles.
    contact = paired & valid & (magnitude < np.radians(2.5)) & (face_angle < np.radians(16))
    away = paired & valid & (magnitude > np.radians(4))
    states = np.where(contact, 'likely_contact', np.where(away, 'likely_away', 'unknown'))
    reliability=valid.astype(float)
    # Brief blinks keep the last measured direction, then fade to neutral.
    # This fallback is flagged and is never classified as observed eye contact.
    last=None;gap=0
    for t in range(T):
        if valid[t]:last=offsets[t].copy();gap=0
        else:
            gap+=1;offsets[t]=last if last is not None else np.zeros(2)
            reliability[t]=max(0.,1.-max(0,gap-6)/6) if last is not None else 0.
    return offsets,reliability,{'observed_eye_frames':int(valid.sum()),
        'reference_frame': reference + 1 if reference is not None else None,
        'requested_reference_frame': requested + 1 if requested is not None else None,
        'calibration': calibration, 'contact_by_frame': states.tolist(),
        'calibration_bias_degrees':np.degrees(bias).tolist(),
        'observed_offset_range_degrees':np.degrees([offsets[valid].min(0), offsets[valid].max(0)]).tolist() if valid.any() else [],
        'estimator':'reference-relative iris position within each eye; face roll orients the offset; angular gains approximate'}


def common_target(eye_centre,camera_position,camera_rotation,offset):
    eye_centre=np.asarray(eye_centre);camera_position=np.asarray(camera_position);R=np.asarray(camera_rotation)
    ray=camera_position-eye_centre;distance=np.linalg.norm(ray)
    if distance<1e-5:raise ValueError('Camera overlaps eye centre')
    local=R.T@(ray/distance)
    desired=direction_from_angles(angles(local)+offset)
    return eye_centre+distance*(R@desired)


def camera_target(eye_centre,camera,offset):
    """Build an eye target from the source video camera transform."""
    matrix=camera.matrix_world
    return common_target(eye_centre,matrix.translation,matrix.to_3x3(),offset)


def paired_iris_axis(axes):
    # Mirrored offsets in stylised iris geometry are part of the neutral
    # expression. Only the common offset should affect binocular gaze.
    if 'L' in axes and 'R' in axes:
        return (axes['L'] + axes['R']).normalized()
    return Vector((0, -1, 0))


def legacy_eye_rotation(head_delta,bone_rest,direction,limit_degrees=20.,rest_forward=None):
    """Same anatomical forward/rest-axis rule as sam_ellen_retarget.correct_gaze.

    Original legacy function uses the camera as target. V2 supplies a target
    inferred from the video instead. No iris projection or independent centering.
    """
    forward=head_delta @ (rest_forward if rest_forward is not None else Vector((0,-1,0)))
    swing=forward.rotation_difference(direction.normalized())
    if swing.angle>np.radians(limit_degrees):
        swing=Quaternion((1,0,0,0)).slerp(swing,float(np.radians(limit_degrees)/swing.angle))
    return swing @ head_delta @ bone_rest,float(np.degrees(swing.angle))
