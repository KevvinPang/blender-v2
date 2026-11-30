"""Video brow motion, additive to Ellen's authored expression shapes."""
import numpy as np
import sys

from natural_motion import write


GAIN = 'mocap_v2_brow_strength'
CHANNELS = tuple(f'mocap_v2_brow_{side}_{part}' for side in ('L', 'R')
                 for part in ('inner', 'outer'))
PATHS = tuple(f'["{k}"]' for k in CHANNELS)
SCORES = ('browInnerUp', 'browOuterUpLeft', 'browOuterUpRight',
          'browDownLeft', 'browDownRight')


def brow_values(face, fps):
    scores = np.array([[row.get(k, np.nan) for k in SCORES] for row in face['shapes']])
    valid = face['valid'] & np.isfinite(scores).all(axis=1)
    result = np.zeros((len(scores), 4))
    if not valid.any():
        return result
    # Use one contiguous, quiet window close to the performer's usual brow pose.
    median = np.median(scores[valid], axis=0)
    width = max(1, round(fps*.35))
    baseline = median
    if len(scores) >= width:
        windows = np.flatnonzero(np.convolve(valid.astype(int), np.ones(width), 'valid') == width)
        if windows.size:
            error = np.where(valid, np.abs(scores-median).sum(axis=1), 0.)
            costs = np.convolve(error, np.ones(width), 'valid')
            start = windows[np.argmin(costs[windows])]
            baseline = np.median(scores[start:start+width], axis=0)
    delta = scores[valid]-baseline
    for side in range(2):
        down = delta[:, 3+side]
        result[valid, 2*side] = delta[:, 0] - down
        result[valid, 2*side+1] = delta[:, side+1] - .65*down
    result = np.sign(result)*np.maximum(abs(result)-.008, 0.)
    result = np.clip(result*1.55, -.62, .72)
    # Fill brief dropouts, fade to neutral inside longer ones.
    ids = np.flatnonzero(valid)
    frames = np.arange(len(scores))
    dist = np.minimum(frames-ids[np.maximum(np.searchsorted(ids, frames, 'right')-1, 0)],
                      ids[np.minimum(np.searchsorted(ids, frames), len(ids)-1)]-frames)
    dist[:ids[0]] = ids[0]-frames[:ids[0]]
    dist[ids[-1]+1:] = frames[ids[-1]+1:]-ids[-1]
    fade = np.clip(1.-np.maximum(dist-round(.07*fps), 0)/max(1., .14*fps), 0., 1.)
    return np.column_stack([np.interp(frames, ids, c[valid]) for c in result.T])*fade[:, None]


def coordinates(key):
    points = np.empty((len(key.data), 3), np.float32)
    key.data.foreach_get('co', points.ravel())
    return points


def bind_brows(scene, rig):
    bound = False
    for obj in scene.objects:
        if obj.type != 'MESH' or obj.find_armature() != rig or not obj.data.shape_keys:
            continue
        keys = obj.data.shape_keys
        if not keys.use_relative or not all(k in keys.key_blocks for k in ('上左','上右')):
            continue
        slots = {i for i,m in enumerate(obj.data.materials) if m and
                 m.name.rsplit('|',1)[-1].strip().split('.')[0] == '眉'}
        ids = np.array(sorted({v for p in obj.data.polygons if p.material_index in slots
                               for v in p.vertices}), dtype=int)
        if not ids.size:
            continue
        base = coordinates(keys.reference_key)
        for side, source in enumerate(('上左','上右')):
            up = keys.key_blocks[source]
            offset = coordinates(up) - coordinates(up.relative_key)
            brow = ids[np.linalg.norm(offset[ids], axis=1) > 1e-6]
            if not brow.size:
                continue
            horizontal = abs(base[brow, 0])
            outer = (horizontal-horizontal.min())/max(np.ptp(horizontal), 1e-6)
            outer = outer**2*(3.-2.*outer)
            for part, weight in enumerate((1.-outer, outer)):
                channel = CHANNELS[2*side+part]
                name = 'V2 '+channel.removeprefix('mocap_v2_')
                key = keys.key_blocks.get(name)
                if key is None:
                    key = obj.shape_key_add(name=name, from_mix=False)
                    pts = base.copy()
                    pts[brow] += weight[:,None]*offset[brow]
                    key.data.foreach_set('co', pts.ravel())
                    key.slider_min = -1.
                if channel not in rig:
                    rig[channel] = 0.
                if GAIN not in rig:
                    rig[GAIN] = 1.
                    rig.id_properties_ui(GAIN).update(min=0., max=1.5, default=1.)
                driver = key.driver_add('value').driver
                driver.type = 'SCRIPTED'
                for variable in list(driver.variables):
                    driver.variables.remove(variable)
                for var, prop in (('motion',channel),('gain',GAIN)):
                    variable = driver.variables.new()
                    variable.name = var
                    variable.targets[0].id = rig
                    variable.targets[0].data_path = f'["{prop}"]'
                driver.expression = 'motion * gain'
                bound = True
        # Rebinding after importing another video must retain an applied face take.
        timeline = sys.modules.get('ellen_expression_timeline')
        settings = getattr(obj, 'ellen_expression_track', None)
        if timeline and hasattr(timeline, 'sync_brow_override') and settings:
            ad = keys.animation_data
            applied = ad.action if ad and ad.action == settings.generated_action else None
            if applied and any(c.data_path == '["mocap_v2_manual_brows"]'
                               for c in timeline.action_curves(applied, ad.action_slot)):
                # Use the saved applied envelope, even if the editor has draft changes.
                timeline.sync_brow_override(obj, None, None, [])
            elif applied and timeline.face_object(scene) == obj:
                timeline.sync_brow_override(obj, applied, ad.action_slot, timeline.intervals(scene))
            else:
                timeline.sync_brow_override(obj, None, None, [])
    return bound


def bake_brows(scene, rig, face):
    if face is None or not bind_brows(scene, rig):
        return False
    values = brow_values(face, scene.render.fps/scene.render.fps_base)
    for path, channel in zip(PATHS, values.T):
        write(rig.animation_data.action, rig, path, 0, channel)
    return True
