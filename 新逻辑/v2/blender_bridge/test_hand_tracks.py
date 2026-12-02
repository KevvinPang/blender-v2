"""Run with Blender --background --python; covers real track handoff failures."""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from mathutils import Matrix, Vector, Quaternion

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrated_bridge import (single_hand_duplicates, smooth_hand_track,
    hand_targets, stabilize_baked_hands, MAP)
from hand_occlusion import unsupported_face_track
from hand_occlusion import recover_contact_pose
from hand_visibility import apply_contour,stabilize_cropped_observations
from hand_refinement import finger_activity, head_contact_motion

size=np.array([720,1280])
flow=np.zeros((8,10,10,2))
uv=np.full((9,21,2),.7);uv[:,0,1]=.97
uv[4,0,0]+=.09
poses=np.zeros((9,21,3))
valid=np.ones(9,bool)
stabilize_cropped_observations(poses,uv,valid,flow,flow)
assert abs(uv[4,0,0]-.7)<.01
uv[4,:,0]+=.15
before=uv.copy()
stabilize_cropped_observations(poses,uv,valid,np.full_like(flow,.08),np.full_like(flow,-.08))
assert np.array_equal(before,uv)
face={'valid':np.ones(20,bool),'landmarks':np.tile([[[.3,.3],[.7,.6]]],(20,1,1))}
uv=np.full((20,21,2),np.nan)
uv[8:12]=[.4,.38]
body=np.full((20,70,2),1500.)
assert unsupported_face_track(uv,face,body,size).sum()==4
body[:,62]=[.42,.4]*size
assert not unsupported_face_track(uv,face,body,size).any()
body[:,62]=1500.
uv[5]=[.29,.4]
assert not unsupported_face_track(uv,face,body,size)[8:12].any()

uv=np.full((20,21,2),.5)
uv[:,9,1]=.6
gesture={'uv':uv,'held':np.zeros(20,bool),'observed':np.ones(20,bool)}
uv[8,8,1]+=.06
assert not finger_activity(gesture,size).any()
uv[8:12,8,1]=.56
activity=finger_activity(gesture,size)
assert activity[:,1].max()>.9 and not activity[:,[0,2,3,4]].any()

count=30
camera_shift=np.sin(np.arange(count)*.5)*.03
landmarks=np.zeros((count,264,2))
landmarks[:,33]=[.4,.4];landmarks[:,263]=[.6,.4]
landmarks[:,:,0]+=camera_shift[:,None]
face={'valid':np.ones(count,bool),'landmarks':landmarks}
palm_uv=np.tile([.64,.5],(count,21,1))
palm_uv[:,0,1]=.58
palm_uv[:,:,0]+=camera_shift[:,None]
track={'uv':palm_uv,'observed':face['valid'],'held':np.zeros(count,bool)}
body={'keypoints_2d':np.zeros((count,70,2)), 'keypoints_3d':np.zeros((count,70,3))}
body['keypoints_2d'][:,62]=palm_uv[:,0]*size
assert not head_contact_motion(track,'L',size,body,face)[0].any()

# A foreshortened palm that disagrees with the body wrist while the tips
# remain stationary must not drive a new arm pose after a dropout.
contact_uv=np.tile([.66,.4],(count,21,1))
contact_uv[:,0]=[.7,.58]
body_wrist=contact_uv[:,0].copy()*size
contact_uv[12,0]=[.68,.43]
contact_uv[11]=np.nan
valid=np.isfinite(contact_uv).all((1,2))
repaired=recover_contact_pose(np.zeros((count,21,3)),contact_uv,valid,face,body_wrist,size)
assert repaired[11:13].all() and np.allclose(contact_uv[12,0],[.7,.58])

# The measured hand extent moves out while the segmented edge stays behind.
visible=np.zeros((4,21,2))+.5
visible[:,:,0]=np.array([.58,.65,.72,.79])[:,None]
flags=np.ones(4,bool)
bound=apply_contour(np.zeros((4,21,3)),visible.copy(),flags.copy(),flags,
    np.ones(4),np.full(4,-1),np.zeros(4,bool),np.ones(4,int),np.full(4,.45),visible)
assert np.allclose(np.diff(bound),.07)
palm_uv[:,:,1]+=.018*np.sin(np.arange(count)*.6)[:,None]
body['keypoints_2d'][:,62]=palm_uv[:,0]*size
assert head_contact_motion(track,'L',size,body,face)[0].max()>.9
track['held'][:]=True
assert not head_contact_motion(track,'L',size,body,face)[0].any()

# A fast, monotone trajectory must not acquire low-pass lag.
track=np.zeros((20,21,3));uv=np.zeros((20,21,2))
track[:,:,0]=np.arange(20)[:,None]*.07
uv[:,:,0]=np.arange(20)[:,None]*.06
original=uv.copy();valid=np.ones(20,dtype=bool)
smooth_hand_track(track,uv,valid)
assert np.allclose(uv,original)
valid[4:7]=False;track[4:7]=np.nan;uv[4:7]=np.nan
smooth_hand_track(track,uv,valid)
assert valid.all() and np.allclose(uv,original)

# One anatomical hand with inconsistent handedness and one bad body wrist.
T=50;pts=np.zeros((21,3))
for finger,x in enumerate([-.04,-.02,0.,.02,.04]):
    for k in range(4):pts[1+finger*4+k]=[x,.035+k*.02,.005*k]
norm=np.full((T,2,21,3),np.nan);world=norm.copy()
scores=np.zeros((T,2));labels=np.full((T,2),'',dtype='<U5')
observed=np.r_[np.arange(0,15),np.arange(32,50)]
for t in observed:
    world[t,0]=pts;norm[t,0]=pts*2+[.25,.5,0]
    scores[t,0]=.99;labels[t,0]='Right'
body=np.zeros((T,70,2));body[:,62]=[180,640];body[:,41]=[600,640]
body[8,62]=[650,640];body[8,41]=[180,640]
bones={}
for side in ['L','R']:
    for name,i in [('Wrist',0),('IndexFinger1',5),('MiddleFinger1',9),('LittleFinger1',17)]:
        bones[name+'_'+side]=SimpleNamespace(head_local=Vector(pts[i]),matrix_local=Matrix.Identity(4))
    for stem,start in [('IndexFinger',5),('MiddleFinger',9),('RingFinger',13),('LittleFinger',17)]:
        for k in range(3):
            bones[f'{stem}{k+1}_{side}']=SimpleNamespace(head_local=Vector(pts[start+k]),matrix_local=Matrix.Identity(4))
rig=SimpleNamespace(data=SimpleNamespace(bones=bones))
K=np.repeat(np.array([[[720.,0,360],[0,720,640],[0,0,1]]]),T,axis=0)
with tempfile.TemporaryDirectory() as folder:
    p=Path(folder)/'hands.npz'
    np.savez(p,normalized_landmarks=norm,world_landmarks=world,scores=scores,labels=labels)
    targets,stats,blends,goals,tracks=hand_targets(p,rig,T,np.repeat(np.eye(3)[None],T,0),K,720,1280,body)
assert stats['R']['observed_frames']==0,stats
assert stats['L']['observed_frames']==len(observed),stats
assert blends[14,'Wrist_L']==1.,'Do not relax before observed exit'
assert 0<blends[15,'Wrist_L']<1.
assert not tracks['L']['valid'][24], 'Long gaps must not be fabricated as observed'
assert blends[32,'Wrist_L']<blends[35,'Wrist_L']

# A duplicated fit with slightly higher confidence must yield to a continuous
# wrist/palm track when its competing fit reverses the hand orientation.
duplicate_count=15;target=7
duplicate_landmarks=np.full((duplicate_count,2,21,3),np.nan)
duplicate_scores=np.zeros((duplicate_count,2))
duplicate_labels=np.full((duplicate_count,2),'',dtype='<U5')
correct=np.zeros((21,3))
correct[0]=[.85,.98,.01]
for finger,base_x in enumerate([.52,.57,.61,.65,.69]):
    start=1+finger*4
    for joint in range(4):
        correct[start+joint]=[base_x-.16*joint,.82-.045*joint,.005*joint]
incorrect=correct.copy()
incorrect[0]=[.17,.72,.01]
for index in range(1,21):
    incorrect[index,:2]=[.17+.018*(index%5),.72+.018*(index%4)]
for frame in [target-1,target+1]:
    duplicate_landmarks[frame,0]=correct
    duplicate_scores[frame,0]=.99
    duplicate_labels[frame,0]='Left'
duplicate_landmarks[target,0]=incorrect
duplicate_landmarks[target,1]=correct
duplicate_scores[target]=[.99,.98]
duplicate_labels[target]=['Left','Left']
single_hand_valid=np.tile([True,False],(duplicate_count,1))
duplicates=single_hand_duplicates(duplicate_landmarks,duplicate_scores,
    duplicate_labels,single_hand_valid)
assert duplicates[target]==(0,1),duplicates
two_hands_valid=single_hand_valid.copy();two_hands_valid[:,1]=True
assert target not in single_hand_duplicates(duplicate_landmarks,duplicate_scores,
    duplicate_labels,two_hands_valid)

# Final-curve filtering must preserve sustained rapid rotation across pi,
# while rejecting a one-frame excursion that both neighbors contradict.
class Bone:
    def __init__(self,name):
        self.name=name;self.rotation_quaternion=Quaternion();self.keys={}
    def keyframe_insert(self,**kwargs):
        self.keys[kwargs['frame']]=self.rotation_quaternion.copy()
names=[n for n in MAP.values() if n.startswith(('Arm_','Elbow_','Wrist_','Thumb','IndexFinger','MiddleFinger','RingFinger','LittleFinger'))]
bones={n:Bone(n) for n in names}
class Scene:
    def frame_set(self,frame):
        for n,b in bones.items():
            step=.15 if n=='Wrist_L' else .3
            b.rotation_quaternion=Quaternion((0,0,1),(frame-1)*step)
            if n=='Wrist_L' and frame==10:
                b.rotation_quaternion=Quaternion((1,0,0),2.)
rig=SimpleNamespace(pose=SimpleNamespace(bones=bones))
report=stabilize_baked_hands(Scene(),rig,20)
assert report['Wrist_L']['spikes_replaced']==1
for frame,q in bones['Wrist_L'].keys.items():
    expected=Quaternion((0,0,1),(frame-1)*.15)
    assert abs(q.dot(expected))>.99999,(frame,q,expected)
for frame,q in bones['Wrist_R'].keys.items():
    expected=Quaternion((0,0,1),(frame-1)*.3)
    assert abs(q.dot(expected))>.99999,(frame,q,expected)
from part_projection import attach_boxes, box_targets

# One visible hand grows across a bounded landmark dropout.
observed = np.array([True, False, False, False, True])
extent = np.array([.2, .3, .5, .3, .2])
box = np.column_stack([.5-extent/2, .5-extent/2, .5+extent/2, .5+extent/2])
hands = {'L': {'observed': observed, 'held': np.zeros(5,bool),
               'valid': np.ones(5,bool), 'uv': np.full((5,21,2),.5)}}
hands['L']['uv'][:,0] = .44
hands['L']['uv'][:,9] = .56
assert not box_targets(hands['L'],30)
measurements = {'boxes_uv': np.stack((box,box),axis=1), 'valid': np.ones((5,2),bool)}
attach_boxes(hands,measurements)
targets = box_targets(hands['L'],30)
assert set(targets)=={1,2,3}
assert np.allclose(targets[2][1],.3)
measurements['valid'][2,0]=False
attach_boxes(hands,measurements)
assert not box_targets(hands['L'],30)
print('HAND_TRACK_TESTS_PASS')
