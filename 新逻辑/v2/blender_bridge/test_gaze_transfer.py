import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from gaze_transfer import calibrated_offsets, common_target, camera_target, source_track, paired_iris_axis, legacy_eye_rotation
from mathutils import Matrix, Quaternion, Vector
from types import SimpleNamespace

T=5
valid=np.ones(T,bool)
lens=np.tile([0.,0.,1.],(T,1))
dirs=lens.copy()
dirs[2]=[.25,0.,.9682458]
offsets,bias=calibrated_offsets(dirs,lens,valid,0)
assert np.allclose(offsets[0],[0,0],atol=1e-6)
assert offsets[2,0]>.2 and abs(bias[0])<1e-6
assert np.allclose(offsets[3],[0,0],atol=1e-6)
target=common_target([0,0,0],[0,0,10],np.eye(3),[0.,0.])
assert np.allclose(target,[0,0,10])
source_camera=SimpleNamespace(matrix_world=Matrix.Translation((0,0,10)))
presentation_camera=SimpleNamespace(matrix_world=Matrix.Translation((5,2,4)))
source_target=camera_target([0,0,0],source_camera,[0.,0.])
assert np.allclose(source_target,[0,0,10])
assert not np.allclose(source_target,presentation_camera.matrix_world.translation)
from eye_geometry import pupil_direction
# The eye controller pivots behind the visible sclera. Contact projects the
# painted pupil onto the optical centre even with an off-axis source lens.
pivot = Vector((0, 0, 0))
lever = Vector((.005, -.037, .002))
centre = Vector((.006, -.028, -.002))
lens = Vector((.06, -.70, .03))
def projected_direction(target):
    axis = pupil_direction(pivot, lever, centre, .018, lens, target)
    return (pivot + axis * lever.length - lens).normalized()
assert projected_direction(lens).angle((centre - lens).normalized()) < .001
aside = lens + Vector((.15, 0, 0))
assert projected_direction(aside).x > projected_direction(lens).x + .001

# A rig without the full body naming scheme can still drive binocular gaze.
from character_rig import eye_bones
from eye_geometry import material_role
class Bones(dict):
    def __iter__(self):
        return iter(self.values())
class EyeRig(dict):
    pass
eye_rig = EyeRig()
eye_rig.pose = SimpleNamespace(bones=Bones((n,SimpleNamespace(name=n)) for n in ('LeftEye','RightEye')))
assert {k:b.name for k,b in eye_bones(eye_rig).items()} == {'L':'LeftEye','R':'RightEye'}
del eye_rig.pose.bones['RightEye']
assert not eye_bones(eye_rig)
class Material(dict):
    pass
mat = Material()
for mat.name,expected in [('independent | 目.002','iris'),('Sclera_L','white'),('Eye Shadow',None)]:
    assert material_role(mat) == expected
marks=np.zeros((3,478,3))
for start,end,top,bottom,iris,x in [(33,133,159,145,468,.35),(362,263,386,374,473,.65)]:
    marks[:,start,:2]=[x-.05,.5]
    marks[:,end,:2]=[x+.05,.5]
    marks[:,top,:2]=[x,.48]
    marks[:,bottom,:2]=[x,.52]
    marks[:,iris:iris+5,:2]=[x,.5]
    marks[1:,iris:iris+5,:2]+=[.01,.004]
# An unreliable subject-right eye during a wink must not steer the binocular ray.
marks[2,468:473,:2]=[.31,.48]
face={'valid':np.ones(3,bool),'landmarks':marks,'rotations':[Quaternion()]*3,
      'shapes':[{'eyeBlinkLeft':0,'eyeBlinkRight':blink} for blink in (0,0,1)]}
K=np.tile([[800,0,500],[0,800,500],[0,0,1]],(3,1,1))
offset,_,stats=source_track(face,K,1000,1000,0)
assert stats['observed_eye_frames']==3
np.testing.assert_allclose(np.degrees(offset[1]),[3.2,-2.6],atol=.02)
np.testing.assert_allclose(offset[2],offset[1],atol=1e-5)
# Rotate, scale and translate the entire face with the eye still in its socket.
# The same transform applied during a real glance must preserve its magnitude.
roll_angle = .32
rotation = np.array([[np.cos(roll_angle), -np.sin(roll_angle)],
                     [np.sin(roll_angle), np.cos(roll_angle)]])
moved = marks.copy()
for t, source in [(1, 0), (2, 1)]:
    moved[t, :, :2] = (marks[source, :, :2] - .5) @ rotation.T * 1.35 + [.64, .36]
moving_face = dict(face, landmarks=moved, rotations=[Quaternion(),
    Quaternion((1, 0, 0), .21), Quaternion((0, 1, 0), -.25)])
moving_K = K.copy()
moving_K[1:, 1, 2] = 420
motion, _, _ = source_track(moving_face, moving_K, 1000, 1000, 0)
np.testing.assert_allclose(motion[1], [0, 0], atol=1e-6)
np.testing.assert_allclose(motion[2], rotation.T @ offset[1], atol=1e-6)
# A wink must not introduce an offset for eyes with different neutral poses.
asymmetric = marks.copy()
asymmetric[:, 473:478, 0] += .009
asymmetric_face = dict(face, landmarks=asymmetric)
for reference in (0, 2):
    motion, _, _ = source_track(asymmetric_face, K, 1000, 1000, reference)
    np.testing.assert_allclose(motion[1], motion[2], atol=1e-6)
    np.testing.assert_allclose(motion[reference], [0, 0], atol=1e-6)
# Automatic calibration needs binocular evidence across multiple frames.
neutral = np.repeat(marks[0:1], 6, axis=0)
auto_face = dict(valid=np.ones(6, bool), landmarks=neutral.copy(),
                 rotations=[Quaternion()] * 6,
                 shapes=[{'eyeBlinkRight': 0, 'eyeBlinkLeft': 0} for _ in range(6)])
intrinsics = np.repeat(K[:1], 6, axis=0)
for iris in (468, 473):
    auto_face['landmarks'][3:5, iris:iris+5, 0] += .022
auto_face['shapes'][5].update(eyeBlinkRight=1, eyeBlinkLeft=1)
for requested in (None, 384, 5):
    motion, _, report = source_track(auto_face, intrinsics, 1000, 1000, requested)
    assert report['calibration'] == 'auto_binocular'
    assert report['contact_by_frame'] == ['likely_contact']*3 + ['likely_away']*2 + ['unknown']
    assert np.degrees(motion[3, 0]) > 6
# Long uninterrupted side gaze cannot supply its own lens-contact baseline.
side_face = dict(auto_face, landmarks=np.repeat(auto_face['landmarks'][3:4], 6, axis=0))
motion, _, report = source_track(side_face, intrinsics, 1000, 1000)
assert report['reference_frame'] is None and np.degrees(motion[0, 0]) > 6
assert report['contact_by_frame'][0] == 'likely_away'
turned = dict(auto_face, landmarks=neutral, rotations=[Quaternion((0,1,0), .7)]*6)
assert source_track(turned, intrinsics, 1000, 1000)[2]['contact_by_frame'][0] == 'likely_away'
for missing in (None, neutral[:, :468], np.full_like(neutral, np.nan)):
    motion, reliability, report = source_track(dict(auto_face, landmarks=missing), intrinsics, 1000, 1000)
    assert report['contact_by_frame'] == ['unknown'] * 6
    assert not reliability.any() and not motion.any()
axes={'L': Vector((.2,-1,.06)).normalized(), 'R': Vector((-.2,-1,.06)).normalized()}
forward=paired_iris_axis(axes)
assert abs(forward.x)<1e-6 and forward.z>0
np.testing.assert_allclose(paired_iris_axis({'L':axes['L']}),[0,-1,0])
left,right=Quaternion((0,0,1),.12),Quaternion((0,0,1),-.12)
look=Vector((.12,-1,.02))
def turn(rest):
    pose,_=legacy_eye_rotation(Quaternion(),rest,look,rest_forward=forward)
    return pose@rest.inverted()
assert turn(left).rotation_difference(turn(right)).angle < 1e-5
from types import SimpleNamespace
from face_controls import gaze_pitch_calibration

class Rig(dict):
    parent = None

rig = Rig()
rig.data = SimpleNamespace(name='艾莲.001', bones={'Eye_L','Eye_R','eyeLf03Joint','eyeRt03Joint'})
assert gaze_pitch_calibration(rig) == (0., 'default')
rig['mocap_v2_gaze_pitch_deg'] = 0.
assert gaze_pitch_calibration(rig) == (0., 'rig')
del rig['mocap_v2_gaze_pitch_deg']
rig.data.bones = {'Eye_L','Eye_R'}
assert gaze_pitch_calibration(rig) == (0., 'default')
print('GAZE_TRANSFER_TESTS_PASSED')
