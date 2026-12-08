"""Order of hand fitting for both Blender entry points.

Export fits depth before temporal stabilization. A current-camera refit uses
the saved tracks and reapplies box depth last in the adjusted camera.
"""
from pathlib import Path

import numpy as np


def fit_fingers_and_edges(scene, rig, tracks, fingers_path, box_transform=None):
    from part_projection import align_parts

    report = {}
    if fingers_path:
        from hamer_pose import apply_hamer_pose
        with np.load(fingers_path) as fingers:
            report['hamer_frames'] = apply_hamer_pose(
                scene, rig, fingers['points'], fingers['valid'], tracks)
            if box_transform is not None and 'boxes_uv' in fingers:
                from part_projection import attach_boxes
                attach_boxes(tracks, fingers, *box_transform)
    align_parts(scene, rig, tracks)
    return report


def finish_hands(scene, rig, tracks, body=None):
    from temporal_denoise import smooth_hand_curves
    from hand_motion_finish import finish_hand_motion
    from arm_clearance import enforce

    frame = scene.frame_current
    try:
        smooth_hand_curves(scene, rig, tracks)
        finish_hand_motion(scene, rig, tracks)
        if body is not None:
            from arm_trajectory import apply as reconcile_arms
            reconcile_arms(scene, rig, tracks, body)
        return enforce(scene, rig, tracks)
    finally:
        scene.frame_set(frame)


def export_hands(scene, rig, tracks, *, body, face, accepted_hands, accepted_tracks,
                 hands_path, fingers_path, fit_python, box_transform):
    from hand_preservation import observations_match, restore
    from hand_refinement import apply as refine_hands
    from hand_motion_finish import add_image_context
    from part_projection import fit_box_depth

    reuse = accepted_hands is not None and observations_match(accepted_tracks, tracks)
    if reuse:
        for side, track in tracks.items():
            for key in ('arm_flex_reference', 'arm_pole_reference', 'hand_depth_reference', 'hand_span_reference'):
                if key in accepted_tracks[side]:
                    track[key] = accepted_tracks[side][key].copy()
        report = restore(scene, rig, accepted_hands, tracks)
    else:
        report = refine_hands(scene, rig, tracks, body=body, face=face)

    report.update(fit_fingers_and_edges(scene, rig, tracks, fingers_path, box_transform))
    if hands_path:
        add_image_context(tracks, Path(hands_path).parent)
    report['box_depth_frames'] = fit_box_depth(scene, rig, tracks)
    if fit_python and not reuse:
        from relative_hand import apply as fit_relative_hand
        report['body_relative_frames'] = fit_relative_hand(
            scene, rig, tracks, face, hands_path, fit_python, body['keypoints_2d'], body['keypoints_3d'])
    repairs = finish_hands(scene, rig, tracks, None if reuse else body)
    from forearm_twist import redistribute
    report['forearm_roll_frames'] = redistribute(scene, rig, tracks)
    return report, repairs


def refit_camera_hands(scene, rig, tracks, fingers_path):
    """Use saved tracks and apply their box depths in the user-adjusted camera."""
    from hand_refinement import apply as refine_hands
    from part_projection import fit_box_depth

    refine_hands(scene, rig, tracks)
    fit_fingers_and_edges(scene, rig, tracks, fingers_path)
    finish_hands(scene, rig, tracks)
    fit_box_depth(scene, rig, tracks)
    from forearm_twist import redistribute
    redistribute(scene, rig, tracks)
