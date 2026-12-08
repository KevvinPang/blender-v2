"""Move axial wrist roll into the forearm without moving the hand in FK."""
import math

from mathutils import Quaternion


def redistribute(scene, rig, tracks):
    sides = {}
    for side, track in tracks.items():
        elbow = rig.pose.bones.get('Elbow_' + side)
        wrist = rig.pose.bones.get('Wrist_' + side)
        if not elbow or not wrist or elbow not in wrist.parent_recursive:
            continue
        chain = [wrist, *wrist.parent_recursive]
        chain = chain[:chain.index(elbow) + 1]
        if any(c.influence and not c.mute for b in chain for c in b.constraints):
            continue
        if any(b.rotation_mode != 'QUATERNION' for b in (elbow, wrist)):
            continue
        sides[side] = (elbow, wrist, len(track['valid']))

    current = scene.frame_current
    previous = {}
    changed = {side: 0 for side in sides}
    try:
        for frame in range(1, max((s[2] for s in sides.values()), default=0) + 1):
            scene.frame_set(frame)
            for side, (elbow, wrist, count) in sides.items():
                if frame > count:
                    continue
                axis = wrist.head - elbow.head
                if axis.length < 1e-6:
                    continue
                axis.normalize()
                eq = elbow.rotation_quaternion.normalized()
                wq = wrist.rotation_quaternion.normalized()
                # Express the elbow-to-wrist line in the wrist's pre-rotation
                # frame. This works with a rotated rest basis or a twist parent.
                wrist_basis = wrist.matrix.to_quaternion() @ wq.inverted()
                local_axis = wrist_basis.inverted() @ axis
                projection = sum(a*b for a, b in zip((wq.x, wq.y, wq.z), local_axis))
                if math.hypot(wq.w, projection) < 1e-5:
                    continue
                angle = math.remainder(2 * math.atan2(projection, wq.w), 2 * math.pi)
                # Keep small offsets. Transfer the entire roll at large angles,
                # so +180 and -180 give the same physical correction.
                t = min(1., max(0., (abs(angle) - math.radians(10)) / math.radians(30)))
                roll = angle * t*t*(3-2*t)
                if roll:
                    elbow_axis = elbow.matrix.to_quaternion().inverted() @ axis
                    eq = eq @ Quaternion(elbow_axis, roll)
                    wq = Quaternion(local_axis, -roll) @ wq
                    changed[side] += 1
                for bone, value in ((elbow, eq), (wrist, wq)):
                    raw = bone.rotation_quaternion.copy()
                    value.make_compatible(previous.get(bone.name, raw))
                    previous[bone.name] = value.copy()
                    if roll or raw.dot(value) < 0:
                        bone.rotation_quaternion = value
                        bone.keyframe_insert(data_path='rotation_quaternion', frame=frame, group=bone.name)
    finally:
        scene.frame_set(current)
    return changed
