"""Compare sampled shoulders with the rendered shoulder line in camera space."""
import numpy as np


def line(degrees):
    return (degrees + 90) % 180 - 90


def angle(vector, vertical, horizontal):
    return line(np.degrees(np.arctan2(vector[..., vertical], vector[..., horizontal])))


def observations(pixels, world, size, quality):
    """The first shoulder is the subject's left. Image Y points down."""
    pair = pixels / size
    margins = np.minimum(pair, 1 - pair).min(axis=2)
    span = pixels[:, 0] - pixels[:, 1]
    depth = world[:, 0] - world[:, 1]
    ratio = abs(depth[:, 0]) / np.maximum(np.linalg.norm(depth, axis=1), 1e-7)
    # A reversed or collapsed shoulder span cannot distinguish front from back.
    front = span[:, 0] > size[0] * .10
    common = np.clip(quality, 0, 1) * (margins.max(axis=1) > 0) * front
    inside = margins.min(axis=1)
    roll = common * np.clip(1 + inside / .20, 0, 1)
    yaw = common * np.clip(inside / .04, 0, 1) * np.clip((ratio - .35) / .4, 0, 1)
    angles = np.column_stack((-angle(span, 1, 0), angle(depth, 2, 0)))
    return angles, np.column_stack((roll, yaw)), margins, front


def orientation_delta(ids, rendered, sam, pose, fps):
    a, aq = sam[:2]
    b, bq = pose[:2]
    diff = abs(line(a - b))
    agreement = np.clip(1 - diff / [12., 18.], 0, 1)
    reliability = np.sqrt(aq * bq) * agreement
    target = line(b + line(a - b) * aq / np.maximum(aq + bq, 1e-8))
    residual = line(target - rendered[ids])
    quality = np.where(np.isfinite(residual) & np.isfinite(reliability), reliability, 0.)
    observed = np.where(quality > 0, residual, 0.)
    curve = np.zeros_like(rendered)
    radius = max(3, fps * .38)
    for frame in range(len(curve)):
        window = abs(ids - frame) <= radius
        time = np.exp(-.5 * ((ids[window] - frame) / (.48 * radius)) ** 2)
        for axis, deadband in enumerate((2., 4.)):
            strength = quality[window, axis]
            if np.count_nonzero(strength > .1) < 3:
                continue
            values = observed[window, axis]
            median = np.median(values[strength > .1])
            weights = time * strength * np.clip(1 - abs(values - median) / 12., 0, 1)
            if weights.sum() < .5:
                continue
            confidence = weights.sum() / time.sum()
            error = np.average(values, weights=weights)
            curve[frame, axis] = np.sign(error) * min(12., max(0., abs(error) - deadband) * confidence)
    return curve


def consensus_yaw(ids, rendered_yaw, sam, pose, visibility, fps):
    estimates = np.column_stack((sam[0][:, 1], pose[0][:, 1]))
    residual = line(estimates - rendered_yaw[ids, None])
    margin = sam[2]
    usable = (sam[3] & pose[3] & (margin.max(1) >= 0) & (margin.min(1) > -.16)
              & (pose[2].min(1) >= 0) & (visibility > .55))
    usable &= (np.max(abs(estimates), axis=1) < 60) & (estimates.prod(1) > 0) & (residual.prod(1) > 0)
    difference = abs(estimates[:, 0] - estimates[:, 1])
    agree = usable & (difference < 10)
    shared = np.sign(residual[:, 0]) * np.maximum(0., np.min(abs(residual), axis=1) - 1.)
    candidate = np.clip(shared, -14., 14.)
    curve = np.zeros(len(rendered_yaw))
    for frame in range(len(curve)):
        window = abs(ids - frame) <= max(6, round(fps * .5))
        reliable = window & agree
        if np.count_nonzero(reliable) < 3:
            continue
        time = np.exp(-.5 * ((ids[window] - frame) / max(1., fps * .22)) ** 2)
        if time[agree[window]].sum() < .65 * time.sum():
            continue
        trust = np.clip((12. - np.median(difference[reliable])) / 7., 0, 1)
        curve[frame] = np.median(candidate[reliable]) * trust
    radius = max(1, round(.22 * fps))
    kernel = np.hanning(2 * radius + 3)[1:-1]
    return np.convolve(np.pad(curve, radius, mode='edge'), kernel / kernel.sum(), mode='valid')
