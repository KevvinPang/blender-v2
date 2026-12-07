"""Sample independent shoulder observations on the SAM source-frame timeline."""
import sys
from pathlib import Path

v2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(v2))
from runtime import working_video

extensions = v2.parents[1] / 'vtuber_tools/apps/Blender52/blender-5.2.2-windows-x64/portable/extensions'
sys.path.insert(0, str(next((extensions / '.local/lib').glob('python*/site-packages'))))
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision


def extract(job, output):
    with np.load(job / 'sam_observations.npz') as body:
        ids = body['frame_indices']
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or (ids < 0).any() or (np.diff(ids) <= 0).any():
        raise ValueError('Invalid SAM sample frame indices')
    image = np.full((len(ids), 2, 4), np.nan)
    world = np.full((len(ids), 2, 3), np.nan)
    model = extensions / 'user_default/media_to_pose/assets/models/pose_landmarker_full.task'
    if model.is_file():
        options = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_buffer=model.read_bytes()),
                                             running_mode=vision.RunningMode.VIDEO)
        cap = cv2.VideoCapture(str(working_video(job)))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError('Invalid working video frame rate')
            next_frame = 0
            last_ms = -1
            with vision.PoseLandmarker.create_from_options(options) as detector:
                for k, frame in enumerate(ids):
                    while next_frame <= frame:
                        if not cap.grab():
                            raise RuntimeError(f'Missing working video frame {next_frame}')
                        next_frame += 1
                    ok, pixels = cap.retrieve()
                    if not ok:
                        raise RuntimeError(f'Could not decode working video frame {frame}')
                    rgb = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
                    last_ms = max(last_ms + 1, round(1000 * int(frame) / fps))
                    result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), last_ms)
                    if result.pose_landmarks and result.pose_world_landmarks:
                        for side, index in enumerate((11, 12)):
                            p = result.pose_landmarks[0][index]
                            w = result.pose_world_landmarks[0][index]
                            image[k, side] = p.x, p.y, p.visibility, p.presence
                            world[k, side] = w.x, w.y, w.z
        finally:
            cap.release()
    else:
        print(f'OBS Shoulder model unavailable: {model}', flush=True)
    np.savez_compressed(output, ids=ids, image=image, world=world)
    print(f'OBS Shoulder pairs {np.isfinite(world).all(axis=(1, 2)).sum()}/{len(ids)}', flush=True)


if __name__ == '__main__':
    extract(Path(sys.argv[1]), Path(sys.argv[2]))
