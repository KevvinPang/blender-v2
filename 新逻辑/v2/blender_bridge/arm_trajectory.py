"""Reconcile sustained camera-space arm errors with observed upper/lower arm directions."""
import numpy as np


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def average_time(values, sigma):
    radius = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    return np.apply_along_axis(lambda v: np.convolve(np.pad(v, radius, mode='edge'), kernel, mode='valid'), 0, values)


def arm_targets(poses, source, body_pixels, wrist_pixels, shoulder_width, observed, fps):
    source_segments = np.diff(source, axis=1)
    lengths = np.linalg.norm(np.diff(poses, axis=1), axis=2)
    valid = (observed & np.isfinite(source_segments).all((1, 2)) &
             (np.linalg.norm(source_segments, axis=2).min(axis=1) > 1e-5) &
             (np.linalg.norm(body_pixels - wrist_pixels, axis=1) < .25 * shoulder_width))
    result = poses.copy()
    if not valid.any():
        return result
    # Interpolate only to evaluate the filtered direction at short detector gaps.
    ids = np.flatnonzero(valid)
    frames = np.arange(len(poses))
    vectors = unit(source_segments)[ids].reshape(len(ids), 6)
    vectors = np.stack([np.interp(frames, ids, col) for col in vectors.T], axis=1)
    target = unit(average_time(vectors.reshape(-1, 2, 3), max(.5, fps * .018)))
    current = unit(np.diff(poses, axis=1))
    reach = lengths.sum(axis=1)
    wrist_error = np.linalg.norm(np.sum((target-current)*lengths[..., None], axis=1), axis=1)
    # Allow lateral retargeting for the rig's proportions when the wrist depth
    # and elbow bend already match; prioritize sustained depth/bend errors.
    depth_error = abs(np.sum((target-current)[:, :, 2] * lengths, axis=1))
    angle = lambda u: np.arccos(np.clip(np.sum(u[:,0]*u[:,1], axis=1), -1., 1.))
    bend_error = abs(angle(current)-angle(target))
    severity = np.maximum.reduce([(depth_error / reach - .075) / .15,
                                  (bend_error - np.radians(10)) / np.radians(18),
                                  (wrist_error / reach - .24) / .15])
    support = average_time(valid.astype(float), max(.5, fps * .035))
    weight = average_time(np.clip(severity, 0, 1) * valid, max(.5, fps * .05))
    weight *= np.clip(support * 2, 0, 1)
    # Reach the tracked direction continuously even through isolated noisy fits.
    dirs = unit(current * (1-weight[:,None,None]) + target * weight[:,None,None])
    dirs = continuous_directions(dirs, target, valid, fps)
    for start, end in visible_runs(valid, fps):
        run = slice(start, end)
        z = dirs[run, :, 2]
        residual = z - target[run, :, 2]
        weight = edge_weight(end-start, fps)[:, None]
        corrected = np.clip(z + weight * np.clip(average_time(residual, .45*fps) - residual, -.09, .09), -.99999, .99999)
        # Preserve the segment azimuth and length while adjusting camera depth.
        xy = dirs[run, :, :2]
        usable = np.linalg.norm(xy, axis=2) > 1e-4
        dirs[run, :, :2] = np.where(usable[...,None], unit(xy)*np.sqrt(1-corrected**2)[...,None], xy)
        dirs[run, :, 2] = np.where(usable, corrected, z)
    result[:,1:] = poses[:,:1] + np.cumsum(dirs * lengths[...,None], axis=1)
    return result


def continuous_directions(directions, measured, valid, fps):
    """Filter fit residuals in visible runs and ease unsupported pose changes."""
    result = directions.copy()
    for start, end in np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2):
        if end - start < 3:
            continue
        # Follow measured motion immediately. Only the rig-to-source offset
        # is expected to vary slowly during an uninterrupted observation.
        offset = directions[start:end] - measured[start:end]
        result[start:end] = unit(measured[start:end] + average_time(offset, max(.5, .11 * fps)))
    # A held or returning hand can change branches over several frames.
    # Spread just those unsupported jumps across their local transition.
    if len(result) > 1:
        angle = np.arccos(np.clip(np.sum(result[1:] * result[:-1], axis=2), -1., 1.)).max(axis=1)
        jumps = (angle * fps > np.radians(280)) & ~(valid[1:] & valid[:-1])
        radius = max(2, round(.11 * fps))
        mask = np.zeros(len(result), bool)
        for i in np.flatnonzero(jumps):
            mask[max(0, i-radius):min(len(mask), i+radius+2)] = True
        for left, stop in np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1,2):
            blend = average_time(result[left:stop], max(.5, .065*fps))
            t = np.arange(stop-left)
            weight = np.clip(np.minimum(t, stop-left-1-t) / radius, 0, 1)
            result[left:stop] = unit(result[left:stop] + weight[:,None,None]*(blend-result[left:stop]))
    return result


def visible_runs(valid, fps):
    return [(a,b) for a,b in np.flatnonzero(np.diff(np.r_[False,valid,False])).reshape(-1,2)
            if b-a >= max(3,round(.12*fps))]


def edge_weight(length, fps):
    t = np.arange(length)
    return np.clip(np.minimum(t, length-1-t) / max(1., .10*fps), 0., 1.)


def palm_basis(points):
    y = unit(points[:,2]-points[:,0])
    across = points[:,1]-points[:,3]
    x = unit(across-y*np.sum(across*y, axis=1)[:,None])
    return np.stack([x,y,np.cross(x,y)], axis=2)


def palm_changes(rig_points, world, observed, fps):
    current = palm_basis(rig_points)
    measured = palm_basis(world[:,[0,5,9,17]])
    changes = np.tile(np.eye(3), (len(current),1,1))
    valid = observed & np.isfinite(measured).all((1,2)) & np.isfinite(current).all((1,2))
    valid &= np.linalg.norm(measured[:,:,2], axis=1) > .99
    valid &= np.linalg.norm(current[:,:,2], axis=1) > .99
    for a,b in visible_runs(valid, fps):
        offset = measured[a:b].transpose(0,2,1) @ current[a:b]
        smooth = average_time(offset, max(.5,.18*fps))
        blend = edge_weight(b-a, fps)[:,None,None]
        u, _, vt = np.linalg.svd(offset + blend*(smooth-offset))
        u[:,:,-1] *= np.linalg.det(u@vt)[:,None]
        changes[a:b] = measured[a:b] @ u @ vt @ current[a:b].transpose(0,2,1)
    return changes


def apply(scene, rig, tracks, body):
    from mathutils import Matrix, Vector
    from hand_motion_finish import write_rotation
    original = scene.frame_current
    try:
        for side, indices in [('L', [5,7,62]), ('R', [6,8,41])]:
            track = tracks.get(side)
            if track is None or not np.any(track['observed']):
                continue
            names = [key + '_' + side for key in ('Arm','Elbow','Wrist')]
            if any(n not in rig.pose.bones for n in names):
                continue
            bones = [rig.pose.bones[n] for n in names]
            palm = [rig.pose.bones.get(n+'_'+side) for n in ('Wrist','IndexFinger1','MiddleFinger1','LittleFinger1')]
            use_palm = all(b is not None for b in palm) and 'world' in track
            palm_points = []
            poses = []
            cv_axes = Matrix.Diagonal((1.,-1.,-1.))
            for frame in range(1,len(track['observed'])+1):
                scene.frame_set(frame)
                transform = scene.camera.matrix_world.inverted() @ rig.matrix_world
                poses.append([list(cv_axes @ (transform @ b.head)) for b in bones])
                if use_palm:
                    palm_points.append([list(cv_axes @ (transform @ b.head)) for b in palm])
            poses = np.array(poses)
            uv = body['keypoints_2d'][...,:2]
            pixels = track['uv'][:,0] * [scene.render.resolution_x, scene.render.resolution_y]
            targets = arm_targets(poses, body['keypoints_3d'][:,indices], uv[:,indices[-1]], pixels,
                                  np.linalg.norm(uv[:,5]-uv[:,6],axis=1), track['observed'],
                                  scene.render.fps / scene.render.fps_base)
            changed = np.max(abs(targets-poses), axis=(1,2)) > 1e-6
            if use_palm:
                wrist_delta = palm_changes(np.asarray(palm_points), track['world'], track['observed'],
                                           scene.render.fps / scene.render.fps_base)
                changed |= np.max(abs(wrist_delta-np.eye(3)),axis=(1,2)) > 1e-6
            for t in np.flatnonzero(changed):
                frame = int(t+1)
                scene.frame_set(frame)
                axes = rig.matrix_world.to_3x3().inverted() @ scene.camera.matrix_world.to_3x3() @ cv_axes
                prior = [b.matrix.to_quaternion() for b in bones]
                for j in (0,1):
                    old = axes @ Vector(poses[t,j+1]-poses[t,j])
                    new = axes @ Vector(targets[t,j+1]-targets[t,j])
                    write_rotation(bones[j],old.rotation_difference(new) @ prior[j],frame)
                wrist = prior[2]
                if use_palm:
                    wrist = (axes @ Matrix(wrist_delta[t]) @ axes.inverted()).to_quaternion() @ wrist
                write_rotation(bones[2],wrist,frame)
    finally:
        scene.frame_set(original)
