"""Fit upper-body rotation against two video observations in the baked shot."""
import numpy as np
from mathutils import Quaternion, Vector
from bpy_extras.object_utils import world_to_camera_view

from torso_angles import angle, consensus_yaw, line, observations, orientation_delta


def rotate(bone, pose, parent_turn, target_turn, frame):
    _, absolute, local = pose
    rotation = local @ absolute.inverted() @ parent_turn.inverted() @ target_turn @ absolute
    rotation.normalize()
    rotation.make_compatible(local)
    bone.rotation_quaternion = rotation
    bone.keyframe_insert(data_path='rotation_quaternion', frame=frame, group=bone.name)


def hand_weights(valid, fps):
    weights = valid.astype(float)
    fade = min(len(valid), max(2, round(fps * .18)))
    for offset in range(1, fade):
        scale = 1 - offset / fade
        weights[offset:] = np.maximum(weights[offset:], valid[:-offset] * scale)
        weights[:-offset] = np.maximum(weights[:-offset], valid[offset:] * scale)
    return weights


def pin_arm(chain, pose, pivot, turn, head_shift, weight, frame):
    arm, elbow, wrist = chain
    old_arm, old_elbow, old_wrist = [pose[b.name][0] for b in chain]
    a, e, w = [pivot + turn @ (p - pivot) for p in (old_arm, old_elbow, old_wrist)]
    goal = w.lerp(old_wrist - head_shift, weight)
    reach_axis = goal - a
    l1, l2 = (old_elbow - old_arm).length, (old_wrist - old_elbow).length
    if min(reach_axis.length, l1, l2) < 1e-6:
        return
    direction = reach_axis.normalized()
    reach = float(np.clip(reach_axis.length, abs(l1 - l2) + 1e-6, l1 + l2 - 1e-6))
    along = (l1*l1 - l2*l2 + reach*reach) / (2 * reach)
    pole = e.lerp(old_elbow - head_shift, weight) - a
    bend = pole - direction * pole.dot(direction)
    if bend.length < 1e-6:
        bend = (e - a) - direction * (e - a).dot(direction)
    if bend.length < 1e-6:
        bend = direction.orthogonal()
    target = a + direction * along + bend.normalized() * np.sqrt(max(0., l1*l1 - along*along))
    arm_turn = (e - a).rotation_difference(target - a) @ turn
    forearm_turn = (w - e).rotation_difference(a + direction * reach - target) @ turn
    rotate(arm, pose[arm.name], turn, arm_turn, frame)
    rotate(elbow, pose[elbow.name], arm_turn, forearm_turn, frame)
    rotate(wrist, pose[wrist.name], forearm_turn, turn.slerp(Quaternion(), weight), frame)


class TorsoFit:
    @classmethod
    def load(cls, scene, rig, mapping, body, ids, path):
        if not path or 3 not in mapping:
            return None
        bones = {joint: rig.pose.bones[name] for joint, name in mapping.items()}
        if any(bones[3] not in list(bones[j].parent_recursive) for j in (15, 16, 17)):
            return None
        with np.load(path) as data:
            if not np.array_equal(data['ids'], ids):
                raise ValueError('Shoulder sample frames differ from SAM samples')
            image, world = data['image'], data['world']
            if not np.isfinite(image).all(axis=(1, 2)).any():
                return None
            return cls(scene, rig, bones, ids, body, image, world)

    def __init__(self, scene, rig, bones, ids, body, image, world):
        self.scene, self.rig, self.bones, self.ids = scene, rig, bones, ids
        self.size = np.array([scene.render.resolution_x, scene.render.resolution_y])
        self.fps = scene.render.fps / scene.render.fps_base
        self.visibility = image[:, :, 2:].min(axis=(1, 2))
        self.sam = observations(body['keypoints_2d'][ids][:, [5, 6]], body['keypoints_3d'][ids][:, [5, 6]], self.size, 1.)
        self.pose = observations(image[:, :, :2] * self.size, world, self.size, self.visibility)

    def shoulder_roll(self, camera, left, right):
        xy = []
        for point in (left, right):
            uv = world_to_camera_view(self.scene, camera, self.rig.matrix_world @ point)
            xy.append(self.size * [uv.x, uv.y])
        return angle(xy[0] - xy[1], 1, 0)

    def measure(self, camera):
        raw = []
        for frame in range(1, self.scene.frame_end + 1):
            self.scene.frame_set(frame)
            left, right = (self.bones[j].head for j in (16, 17))
            basis = camera.matrix_world.inverted() @ self.rig.matrix_world
            span = np.asarray(basis @ left - basis @ right) * [1, 1, -1]
            raw.append([self.shoulder_roll(camera, left, right), angle(span, 2, 0)])
        return np.array(raw)

    def align(self, camera, pin_head=False):
        original = self.scene.frame_current
        try:
            raw = self.measure(camera)
            delta = orientation_delta(self.ids, raw, self.sam, self.pose, self.fps)
            self.bake(camera, delta, pin_head=pin_head)
            return dict(samples=int(len(self.ids)), roll_frames=int((abs(delta[:, 0]) > .1).sum()),
                        yaw_frames=int((abs(delta[:, 1]) > .1).sum()))
        finally:
            self.scene.frame_set(original)

    def refine_yaw(self, camera, tracks):
        original = self.scene.frame_current
        try:
            raw = self.measure(camera)
            yaw = consensus_yaw(self.ids, raw[:, 1], self.sam, self.pose, self.visibility, self.fps)
            self.bake(camera, np.column_stack((np.zeros_like(yaw), yaw)), pin_head=True, tracks=tracks)
            return dict(consensus_frames=int((abs(yaw) > .1).sum()), consensus_max_deg=float(abs(yaw).max()))
        finally:
            self.scene.frame_set(original)

    def bake(self, camera, delta, pin_head, tracks=None):
        scene, rig, bones = self.scene, self.rig, self.bones
        torso, head = bones[3], bones[15]
        chains = []
        for side, joints in [('L', (16, 18, 20)), ('R', (17, 19, 21))]:
            if tracks and side in tracks and all(j in bones for j in joints):
                chain = [bones[j] for j in joints]
                if all(a in list(b.parent_recursive) for a, b in zip(chain, chain[1:])):
                    chains.append((chain, hand_weights(tracks[side]['valid'], self.fps)))
        moving = [torso, head] + [bone for chain, _ in chains for bone in chain]
        identity = Quaternion()
        for i, (roll, yaw) in enumerate(delta):
            if max(abs(roll), abs(yaw)) < (1e-5 if pin_head else .001):
                continue
            frame = i + 1
            scene.frame_set(frame)
            pose = {b.name: (b.head.copy(), b.matrix.to_quaternion(), b.rotation_quaternion.copy()) for b in moving}
            pivot = pose[torso.name][0]
            head_pos = pose[head.name][0]
            screen_pivot = head_pos if pin_head else pivot
            left, right = [bones[j].head.copy() for j in (16, 17)]
            target = self.shoulder_roll(camera, left, right) + roll
            axes = rig.matrix_world.to_quaternion().inverted() @ camera.matrix_world.to_quaternion()
            turn = Quaternion(axes @ Vector((0, 1, 0)), float(np.radians(yaw)))
            for _ in range(2):
                predicted = self.shoulder_roll(camera, screen_pivot + turn @ (left - screen_pivot),
                                               screen_pivot + turn @ (right - screen_pivot))
                turn = Quaternion(axes @ Vector((0, 0, 1)), float(np.radians(line(target - predicted)))) @ turn
            if pin_head:
                shift = head_pos - (pivot + turn @ (head_pos - pivot))
                world_shift = rig.matrix_world.to_3x3() @ shift
                if rig.parent:
                    parent = rig.parent.matrix_world @ rig.matrix_parent_inverse
                    world_shift = parent.to_3x3().inverted() @ world_shift
                rig.location += world_shift
                rig.keyframe_insert(data_path='location', frame=frame)
                for chain, weights in chains:
                    if weights[i] > 0:
                        pin_arm(chain, pose, pivot, turn, shift, weights[i], frame)
            rotate(torso, pose[torso.name], identity, turn, frame)
            rotate(head, pose[head.name], turn, identity, frame)
