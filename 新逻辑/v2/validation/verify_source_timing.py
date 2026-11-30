"""Run inside Blender on the request snapshot, with -- <finished job directory>."""
import json
import sys
from pathlib import Path

import bpy
import cv2
import mocap_v2
from natural_motion import curve_map
from sam_ellen_editing import sound_strips

job = Path(sys.argv[-1])
request = json.loads((job / "request.json").read_text(encoding="utf-8"))
video = cv2.VideoCapture(request["video"])
fps = video.get(cv2.CAP_PROP_FPS)
count = 0
while video.grab():
    count += 1
video.release()
scene = bpy.context.scene
rig = scene.objects[request["rig"]]
mocap_v2.import_result(scene, rig, str(job / "result.json"), request["video"],
                       {"video_audio": True, "video_audio_lipsync": False})
animation = rig.animation_data
curves = curve_map(animation.action, animation.action_slot)
frames = {round(key.co.x) for (path, index), curve in curves.items()
          if path.startswith("pose.bones[") for key in curve.keyframe_points}
audio = [(strip.frame_final_start, strip.frame_final_end) for strip in sound_strips(scene)
         if not strip.mute and strip.get("sam_audio_owner") == rig.name]
print("SOURCE_TIMING", count, fps, scene.frame_start, scene.frame_end,
      scene.render.fps / scene.render.fps_base, audio, flush=True)
assert abs(scene.render.fps / scene.render.fps_base - fps) < .0001
assert scene.frame_start == 1 and scene.frame_end == count
assert set(range(1, count + 1)) <= frames
assert (1, count + 1) in audio, "Use a test clip with an audio stream"
