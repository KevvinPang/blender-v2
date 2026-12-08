"""Apply the same body-relative placement to both hands in the final camera."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from hand_motion_finish import write_rotation
from hand_refinement import STEMS, intrinsics
from mathutils import Matrix


def apply(scene, rig, tracks, face, hands_path, python, body_uv=None, body_xyz=None):
    return {
        side: fit_side(
            scene, rig, tracks.get(side), side, face, hands_path, python, body_uv, body_xyz
        )
        for side in ("L", "R")
    }


def fit_side(scene, rig, track, side, face, hands_path, python, body_uv, body_xyz=None):
    if not python or not hands_path or track is None or not np.any(track["observed"]):
        return 0
    bones = rig.pose.bones
    joint_names = [name + "_" + side for name in ("Shoulder", "Arm", "Elbow", "Wrist")]
    chains = [
        [f"{stem}{i + int(stem != 'Thumb')}_{side}" for i in range(3)]
        for stem, _ in STEMS
    ]
    anchors = ["eyeRt03Joint", "eyeLf03Joint", "faceMdNoseJoint"]
    lips = [f"lip{i:02}Joint" for i in range(1, 18)]
    digit_names = [name for chain in chains for name in chain]
    if any(name not in bones for name in joint_names + digit_names):
        return 0
    joints = [bones[name] for name in joint_names]
    digits = [[bones[name] for name in chain] for chain in chains]
    count = len(track["observed"])
    body_names = [
        "Arm_L",
        "Arm_R",
        "LowerBody",
        "LowerBody",
        "Knee_L",
        "Knee_R",
        "Ankle_L",
        "Ankle_R",
    ]
    body = (
        np.full((count, 8, 2), np.nan)
        if body_uv is None
        else body_uv[:, [5, 6, 9, 10, 11, 12, 13, 14], :2]
    )
    has_face = (
        face is not None
        and face.get("landmarks") is not None
        and face["landmarks"].shape[1] > 473
        and all(n in bones for n in anchors + lips)
    )
    raw = np.full((count, 21, 2), np.nan)
    with np.load(hands_path) as archive:
        hands = archive["normalized_landmarks"][..., :2]
    for t in np.flatnonzero(track["observed"]):
        candidates = hands[t, np.isfinite(hands[t]).all((1, 2))]
        if len(candidates):
            distance = np.abs(candidates - track["uv"][t]).mean((1, 2))
            raw[t] = candidates[np.argmin(distance)]
    positions, cameras, faces, body_points = [], [], [], []
    cv_axes = np.diag([1.0, -1.0, -1.0])
    original_frame = scene.frame_current
    try:
        for t in range(count):
            scene.frame_set(t + 1)
            cam = scene.camera
            axes = np.array(cam.matrix_world.to_3x3().normalized()) @ cv_axes
            origin = np.array(cam.matrix_world.translation)

            def point(v, camera_origin=origin, camera_axes=axes):
                return (np.array(rig.matrix_world @ v) - camera_origin) @ camera_axes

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
            if has_face:
                mouth = np.mean([point(bones[name].head) for name in lips], axis=0)
                faces.append([point(bones[name].head) for name in anchors] + [mouth])
            else:
                faces.append(np.full((4, 3), np.nan))
            body_points.append(
                [
                    point(bones[n].head) if n in bones else [np.nan] * 3
                    for n in body_names
                ]
            )
            cameras.append(intrinsics(scene, cam))
        with TemporaryDirectory(prefix="mocap_hand_") as temp:
            inputs, result = (
                Path(temp) / name for name in ("inputs.npz", "result.npz")
            )
            arm_evidence = {}
            if body_xyz is not None and body_uv is not None:
                ids = [5, 7, 62] if side == "L" else [6, 8, 41]
                arm_evidence = dict(source_arm=body_xyz[:, ids], source_wrist_uv=body_uv[:, ids[-1], :2])
            np.savez(
                inputs,
                p=positions,
                K=cameras,
                face_points=faces,
                raw=raw,
                landmarks=face["landmarks"][..., :2]
                if has_face
                else np.full((count, 474, 2), np.nan),
                face_valid=face["valid"] if has_face else np.zeros(count, bool),
                body_uv=body,
                body_points=body_points,
                size=[scene.render.resolution_x, scene.render.resolution_y],
                fps=scene.render.fps / scene.render.fps_base,
                **({"hand_world": track["world"]} if "world" in track else {}),
                **arm_evidence,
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
