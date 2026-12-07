"""Check phone-video rotation before inference, including previously cached frames."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_dynamic_camera import prepare_working_video, video_rotation


def ffmpeg(*args):
    return subprocess.check_output(['ffmpeg', '-v', 'error', '-nostdin', *map(str, args)])


def frame_times(video):
    data = subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_frames',
        '-show_entries', 'frame=best_effort_timestamp_time', '-of', 'json', str(video),
    ])
    return [f['best_effort_timestamp_time'] for f in json.loads(data)['frames']]


class VideoOrientationTest(unittest.TestCase):
    def test_display_pixels_timing_and_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / 'source.mp4'
            ffmpeg('-f', 'lavfi', '-i', 'testsrc2=s=96x64:r=30:d=0.3',
                   '-vf', "select='not(eq(n,3))'", '-fps_mode', 'vfr',
                   '-c:v', 'libx264', original)
            plain = prepare_working_video(original, root)
            self.assertEqual(plain.read_bytes(), original.read_bytes())
            (root / 'source_bbox.npz').touch()
            self.assertEqual(prepare_working_video(original, root), plain)
            for rotation, transform in [(90, 'transpose=cclock'), (180, 'hflip,vflip'),
                                        (270, 'transpose=clock')]:
                with self.subTest(rotation=rotation):
                    job = root / str(rotation)
                    job.mkdir()
                    tagged = job / 'phone.mp4'
                    ffmpeg('-display_rotation', rotation, '-i', original, '-c', 'copy', tagged)
                    cache = job / 'phone_bbox.npz'
                    cache.touch()
                    with self.assertRaisesRegex(ValueError, 'orientation'):
                        prepare_working_video(tagged, job)
                    cache.unlink()
                    working = prepare_working_video(tagged, job)
                    self.assertEqual(video_rotation(working), 0)
                    self.assertEqual(frame_times(working), frame_times(tagged))
                    raw = ['-frames:v', '1', '-pix_fmt', 'gray', '-f', 'rawvideo', '-']
                    expected = ffmpeg('-i', original, '-vf', transform, *raw)
                    actual = ffmpeg('-noautorotate', '-i', working, *raw)
                    self.assertEqual(len(actual), len(expected))
                    self.assertLess(sum(abs(a-b) for a, b in zip(actual, expected)) / len(expected), 3)
                    cache.touch()
                    self.assertEqual(prepare_working_video(tagged, job), working)


if __name__ == '__main__':
    unittest.main()
