"""Apply the face-relative left-hand fit to the final camera take."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from mathutils import Matrix

from hand_motion_finish import write_rotation
from hand_refinement import STEMS, intrinsics


def apply(scene, rig, tracks, face, hands_path, python):
    track = tracks.get("L")
    if (
        not python
        or not hands_path
        or face is None
        or face.get("landmarks") is None
        or face["landmarks"].shape[1] <= 473
        or track is None
        or not np.any(track["observed"] & face["valid"])
    ):
        return 0
    bones = rig.pose.bones
    joint_names = [name + "_L" for name in ("Shoulder", "Arm", "Elbow", "Wrist")]
    chains = [
        [f"{stem}{i + int(stem != 'Thumb')}_L" for i in range(3)] for stem, _ in STEMS
    ]
    anchors = ["eyeRt03Joint", "eyeLf03Joint", "faceMdNoseJoint"]
    lips = [f"lip{i:02}Joint" for i in range(1, 18)]
    if any(
        name not in bones for name in joint_names + sum(chains, []) + anchors + lips
    ):
        return 0
    joints = [bones[name] for name in joint_names]
    digits = [[bones[name] for name in chain] for chain in chains]
    count = len(track["observed"])
    raw = np.full((count, 21, 2), np.nan)
    with np.load(hands_path) as archive:
        hands = archive["normalized_landmarks"][..., :2]
    for t in np.flatnonzero(track["observed"]):
        candidates = hands[t, np.isfinite(hands[t]).all((1, 2))]
        if len(candidates):
            distance = np.abs(candidates - track["uv"][t]).mean((1, 2))
            raw[t] = candidates[np.argmin(distance)]
    positions, cameras, faces = [], [], []
    cv_axes = np.diag([1.0, -1.0, -1.0])
    original_frame = scene.frame_current
    try:
        for t in range(count):
            scene.frame_set(t + 1)
            cam = scene.camera
            axes = np.array(cam.matrix_world.to_3x3().normalized()) @ cv_axes
            origin = np.array(cam.matrix_world.translation)

            def point(v):
                return (np.array(rig.matrix_world @ v) - origin) @ axes

            positions.append(
                [point(b.head) for b in joints]
                + [
                    point(v)
                    for chain in digits
                    for v in (
                        chain[0].head,
                        chain[1].head,
                        chain[2].head,
                        chain[2].tail,
                    )
                ]
            )
            mouth = np.mean([point(bones[name].head) for name in lips], axis=0)
            faces.append([point(bones[name].head) for name in anchors] + [mouth])
            cameras.append(intrinsics(scene, cam))
        with TemporaryDirectory(prefix="mocap_hand_") as temp:
            inputs, result = (
                Path(temp) / name for name in ("inputs.npz", "result.npz")
            )
            np.savez(
                inputs,
                p=positions,
                K=cameras,
                face_points=faces,
                raw=raw,
                landmarks=face["landmarks"][..., :2],
                face_valid=face["valid"],
                size=[scene.render.resolution_x, scene.render.resolution_y],
                fps=scene.render.fps / scene.render.fps_base,
            )
            subprocess.run(
                [
                    python,
                    Path(__file__).with_name("relative_hand_fit.py"),
                    inputs,
                    result,
                ],
                check=True,
            )
            with np.load(result) as archive:
                turns, active = archive["turn"], np.flatnonzero(archive["active"])
        for t in active:
            frame = int(t + 1)
            scene.frame_set(frame)
            axes = np.array(scene.camera.matrix_world.to_3x3().normalized()) @ cv_axes
            basis = rig.matrix_world.to_quaternion().to_matrix().transposed() @ Matrix(
                axes
            )
            prior = [bone.matrix.to_quaternion().copy() for bone in joints]
            for bone, delta, rotation in zip(joints, turns[t], prior):
                change = basis @ Matrix(delta) @ basis.transposed()
                write_rotation(bone, change.to_quaternion() @ rotation, frame)
        return len(active)
    finally:
        scene.frame_set(original_frame)
