"""Keep unseen arms clear of the torso and retain observed wrist turns."""
import math

import bpy
import numpy as np
from mathutils import Quaternion, Vector
from bpy_extras.object_utils import world_to_camera_view

from arm_entry import ease, redirect
from hand_refinement import STEMS


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def write_rotation(bone, desired, frame):
    inherited = bone.parent.matrix @ bone.parent.bone.matrix_local.inverted() @ bone.bone.matrix_local
    local = inherited.to_quaternion().inverted() @ desired
    local.make_compatible(bone.rotation_quaternion)
    bone.rotation_quaternion = local
    bone.keyframe_insert(data_path='rotation_quaternion', frame=frame, group=bone.name)
    bpy.context.view_layer.update()


def clear_direction(origin, direction, length, width, sign):
    # An inscribed torso ellipse in the character's horizontal plane. A bent
    # forearm may cross the midline in front of it. Test the entire segment.
    ray = direction.normalized()
    for _ in range(16):
        end = origin + length * ray
        start_xy = np.array([origin.x / width, origin.y / (.76 * width)])
        delta = np.array([(end.x-origin.x) / width, (end.y-origin.y) / (.76 * width)])
        u = np.clip(-start_xy.dot(delta) / max(delta.dot(delta), 1e-12), 0., 1.)
        if np.linalg.norm(start_xy+u*delta) >= .99:
            break
        ray = (ray + Vector((sign*.1, 0, 0))).normalized()
    return ray


def partial_bottom_exits(track, fps):
    """A falling fingertip can leave the crop before a full wrist crossing."""
    obs = track['observed']
    exits = np.zeros(len(obs), bool)
    partial = track.get('part_anchor', np.full(len(obs), -1)) >= 0
    predicted = (track['edge'] == 3) & track['held'] & ~obs & ~partial
    predicted &= ~track['elbow_visible'] & ~track.get('flow_supported', np.zeros(len(obs), bool))
    for first, end in runs(predicted):
        if first < 2 or not partial[first-1] or np.isfinite(track['boundary'][first:end]).any():
            continue
        left = first-1
        while left and first-left < round(.25*fps) and partial[left-1]:
            left -= 1
        tips = track['uv'][left:first, [4,8,12,16,20], 1]
        if len(tips) < 2 or not np.isfinite(tips).all():
            continue
        # Even the highest remaining fingertip is nearing the bottom and moving out.
        top = tips.min(axis=1)
        if top[-1] >= .78 and top[-1]-top[0] >= .08:
            exits[first:end] = True
    return exits


def lower_departures(scene, rig, side, track, fps, partial_only=False):
    if 'elbow_visible' not in track or 'boundary' not in track:
        return
    obs = track['observed']
    distal = track.get('part_anchor', np.full(len(obs), -1)) >= 0
    boundary = track['boundary']
    partial_exit = partial_bottom_exits(track, fps)
    outside = partial_exit.copy()
    if not partial_only:
        outside |= (track['edge'] == 3) & (boundary >= 1.) & ~obs & ~distal
    seen = obs | distal | track['elbow_visible'] | track.get('flow_supported', False)
    arm, elbow, wrist = [rig.pose.bones[n+'_'+side] for n in ('Arm','Elbow','Wrist')]
    torso = rig.pose.bones['UpperBody2']
    sign = 1 if side == 'L' else -1
    fade = max(5, round(fps*.42))
    for first, last in runs(outside):
        inferred = partial_exit[first]
        if first == 0 or not (inferred or np.any((track['edge'][max(0,first-5):first] == 3)
                                    & (boundary[max(0,first-5):first] < 1.))):
            continue
        stop = first
        while stop < min(len(obs), last+2*fade) and not seen[stop]:
            if track['valid'][stop] and not outside[stop]:
                break
            stop += 1
        if stop-first < fade:
            continue
        # Let the visible fingertips finish their descent in the render camera.
        # Source and character can cross the bottom border a frame apart.
        tips = [rig.pose.bones[f'{stem}{2 if stem=="Thumb" else 3}_{side}'] for stem,_ in STEMS]
        for t in range(first,first if inferred else min(first+3,last)):
            scene.frame_set(int(t+1))
            if max(world_to_camera_view(scene,scene.camera,rig.matrix_world@b.tail).y for b in tips) <= 0:
                first = t+1
                break
        scene.frame_set(int(first))
        def body_rotation():
            return torso.matrix.to_quaternion() @ torso.bone.matrix_local.to_quaternion().inverted()
        anchor = [body_rotation().inverted() @ b.matrix.to_quaternion() for b in (arm,elbow)]
        hand_anchor = wrist.rotation_quaternion.copy()
        width = .84 * abs(arm.bone.head_local.x - torso.bone.head_local.x)
        for t in range(first, stop):
            scene.frame_set(int(t+1))
            body = body_rotation()
            release = ease((t-first+1)/(max(5,round(.28*fps)) if inferred else fade))
            rejoin = ease(1.-(stop-t)/fade) if stop<len(obs) else 0.
            original = [b.matrix.to_quaternion() for b in (arm,elbow)]
            hand_original = wrist.rotation_quaternion.copy()
            for k,(bone,child,offset) in enumerate(((arm,elbow,(sign*.20,-.06,-1.)),
                                                     (elbow,wrist,(sign*.13,-.30,-1.)))):
                bind = bone.bone.matrix_local.to_quaternion()
                length = (child.head-bone.head).length
                axis = (bind.inverted() @ (child.bone.head_local-bone.bone.head_local)).normalized()
                neutral = redirect(bind,axis,Vector(offset).normalized())
                rotation = anchor[k].slerp(neutral,release).slerp(body.inverted()@original[k],rejoin)
                origin = body.inverted() @ (bone.head-torso.head)
                ray = clear_direction(origin, rotation@axis, length, width, sign)
                write_rotation(bone, body@redirect(rotation,axis,ray),int(t+1))
            if inferred:
                # Relax the wrist in the forearm frame once even the fingertips leave.
                wrist.rotation_quaternion = hand_anchor.slerp(Quaternion(),release).slerp(hand_original,rejoin)
                wrist.keyframe_insert(data_path='rotation_quaternion',frame=int(t+1),group=wrist.name)


def lower_arrivals(scene, rig, side, track, fps):
    """Reconstruct the unobserved lead-in to a hand rising from below frame."""
    if 'elbow_visible' not in track:
        return
    evidence = (track['observed'] | track['elbow_visible'] |
                (track.get('part_anchor', -1) >= 0) | track.get('flow_supported', False))
    evidence |= np.isfinite(track.get('boundary', np.nan)) & (track.get('boundary', np.nan)<1.)
    predicted = (track['edge']==3) & track['held'] & ~evidence
    torso = rig.pose.bones['UpperBody2']
    arm,elbow,wrist = [rig.pose.bones[n+'_'+side] for n in ('Arm','Elbow','Wrist')]
    sign = 1 if side=='L' else -1
    bones = (arm,elbow,wrist)
    width = .84*abs(arm.bone.head_local.x-torso.bone.head_local.x)
    bind = [b.bone.matrix_local.to_quaternion() for b in bones]
    axis = [(q.inverted()@(child.bone.head_local-b.bone.head_local)).normalized()
            for b,child,q in zip(bones,bones[1:],bind)]
    neutral = [redirect(q,v,Vector(offset).normalized()) for q,v,offset in
               zip(bind,axis,((sign*.20,-.06,-1.),(sign*.13,-.30,-1.)))]
    neutral.append(bind[2])
    def body_rotation():
        return torso.matrix.to_quaternion()@torso.bone.matrix_local.to_quaternion().inverted()
    for first,end in runs(predicted):
        if end>=len(evidence) or not evidence[end] or end-first<2:
            continue
        # A bottom exit followed by unrelated elbow evidence is not an arrival.
        if not (track['observed'][end] or track.get('part_anchor',np.full(len(evidence),-1))[end]>=0):
            continue
        uv = track['uv'][end]
        if not np.isfinite(uv).all() or np.max(uv[:,1])<.89:
            continue
        left = first
        while left and first-left<round(.4*fps) and not evidence[left-1] and not track['valid'][left-1]:
            left-=1
        scene.frame_set(int(end+1))
        finish = [body_rotation().inverted()@b.matrix.to_quaternion() for b in bones]
        scene.frame_set(int(max(1,left)))
        start = [body_rotation().inverted()@b.matrix.to_quaternion() for b in bones]
        for t in range(left,end):
            scene.frame_set(int(t+1))
            body = body_rotation()
            settle = ease((t-left+1)/max(round(.18*fps),first-left,1)) if left else 1.
            u = ease((t-first)/max(1,end-first))
            for k,bone in enumerate(bones):
                base = start[k].slerp(neutral[k],settle)
                rotation = base.slerp(finish[k],u)
                if k<2:
                    # Interpolate the segment direction separately from axial twist.
                    start_ray = base@axis[k]
                    end_ray = finish[k]@axis[k]
                    ray = start_ray.slerp(end_ray,u,rotation@axis[k])
                    ray = clear_direction(body.inverted()@(bone.head-torso.head),ray,
                                          (bones[k+1].head-bone.head).length,width,sign)
                    rotation = redirect(rotation,axis[k],ray)
                write_rotation(bone,body@rotation,int(t+1))


def motion_residual(diff, valid, fps):
    # Recover the missing short-term rotation, preserving the character's
    # accepted average wrist orientation and each episode's endpoints.
    result = np.full(len(valid), np.nan)
    radius = max(4,round(.26*fps))
    for start,end in runs(valid):
        if end-start < 6:
            continue
        segment = diff[start:end]
        fine = np.convolve(np.pad(segment,1,mode='edge'),[.12,.76,.12],mode='valid')
        for k in range(1,len(segment)-1):
            ids = np.arange(max(0,k-radius),min(len(segment),k+radius+1))
            slow = np.average(segment[ids],weights=np.exp(-.5*((ids-k)/(.55*radius))**2))
            result[start+k] = (fine[k]-slow)*ease(min(k,len(segment)-1-k)/3.)
    return result


def wrist_turns(scene, rig, side, track, fps):
    valid = track['observed'] & ~track['held'] & (track['confidence'] >= .75)
    valid &= track.get('part_anchor',np.full(len(valid),-1)) < 0
    valid &= np.isclose(track.get('occlusion_scale',1.),1.)
    valid &= ~track.get('digit_gap',np.zeros(len(valid),bool))
    valid &= ~track.get('face_contact',np.zeros(len(valid),bool))
    if not valid.any():
        return
    wrist = rig.pose.bones['Wrist_'+side]
    digits = [[rig.pose.bones[f'{stem}{j if stem=="Thumb" else j+1}_{side}']
               for j in range(3)] for stem,_ in STEMS]
    size = np.array([scene.render.resolution_x,scene.render.resolution_y])
    observed = track['uv']*size
    target = np.full_like(observed,np.nan)
    camera_roll = np.zeros(len(valid))
    face_center = np.zeros((len(valid),2))
    def pixel(p):
        v = world_to_camera_view(scene,scene.camera,rig.matrix_world@p)
        return np.array([v.x,1-v.y])*size
    for t in np.flatnonzero(valid):
        scene.frame_set(int(t+1))
        up = scene.camera.matrix_world.to_quaternion().inverted() @ Vector((0,0,1))
        camera_roll[t] = math.atan2(up.x,up.y)
        points = [wrist.head]
        for chain in digits:
            points.extend([b.head for b in chain]+[chain[-1].tail])
        for i,p in enumerate(points):
            target[t,i] = pixel(p)
        face_center[t] = .5*(pixel(rig.pose.bones['Eye_L'].head)+pixel(rig.pose.bones['Eye_R'].head))
    def directions(points,a,b):
        v = points[:,b]-points[:,a]
        return np.arctan2(v[:,0],-v[:,1]), np.linalg.norm(v,axis=1)
    residuals, weights = [], []
    # Palm width and finger rays survive many wrist crops. A curled digit or
    # changing articulation must not rotate the whole hand.
    rays = [(17,5),(0,9)]
    for tip in (8,12,16,20):
        rays.extend((base,tip) for base in (5,9,13,17))
    for a,b in rays:
        src, span = directions(observed,a,b)
        dst, dst_span = directions(target,a,b)
        inside = ((track['uv'][:,[a,b]] >= 0) & (track['uv'][:,[a,b]] <= 1)).all(axis=(1,2))
        good = valid & inside & (np.minimum(span,dst_span) > .045*min(size))
        if b in (8,12,16,20):
            finger = observed[:,b-3:b+1]
            arc = np.linalg.norm(np.diff(finger,axis=1),axis=2).sum(axis=1)
            direct = np.linalg.norm(finger[:,-1]-finger[:,0],axis=1)
            good &= (direct > .91*arc) & (direct > .09*min(size))
        if 'background_roll' in track:
            src = src-track['background_roll']
            dst = dst-camera_roll
        diff = np.zeros(len(valid))
        for left,right in runs(good):
            diff[left:right] = np.unwrap(src[left:right])-np.unwrap(dst[left:right])
        res = motion_residual(diff,good,fps)
        residuals.append(res)
        weights.append(np.where(np.isfinite(res),span,0.))
    for t in np.flatnonzero(valid):
        values = np.array(residuals)[:,t]
        weight = np.array(weights)[:,t]
        keep = weight>0
        if keep.sum()<2:
            continue
        vals,wt = values[keep],weight[keep]
        main = vals[np.argmax(wt)]
        agree = abs(vals-main)<math.radians(8)
        if agree.sum()<2:
            continue
        angle = np.average(vals[agree],weights=wt[agree])
        angle = np.sign(angle)*np.clip(abs(angle)-math.radians(.65),0,math.radians(15))
        if not angle:
            continue
        scene.frame_set(int(t+1))
        toward = (rig.matrix_world.inverted()@scene.camera.matrix_world.translation-wrist.head).normalized()
        write_rotation(wrist,Quaternion(toward,-angle)@wrist.matrix.to_quaternion(),int(t+1))
        for i in (5,9,13,17):
            target[t,i] = pixel(digits[i//4][0].head)
    if 'face_center' not in track:
        return
    # After matching tilt, the remaining shared knuckle motion belongs to
    # the arm. Work relative to the face to reject handheld camera translation.
    bases = [5,9,13,17]
    src = observed[:,bases]-track['face_center'][:,None]*size
    dst = target[:,bases]-face_center[:,None]
    inside = ((track['uv'][:,bases]>=0)&(track['uv'][:,bases]<=1)).all(axis=2)
    steps = np.zeros((len(valid),2))
    measured = valid & np.isfinite(src).all(axis=(1,2))
    good = measured.copy()
    coherent = np.zeros(len(valid))
    for t in range(1,len(valid)):
        common = inside[t]&inside[t-1]
        if not measured[t-1] or not measured[t] or common.sum()<2:
            good[t] = False
            continue
        velocity = (src[t]-src[t-1])[common]
        motion = np.median(velocity,axis=0)
        spread = np.median(np.linalg.norm(velocity-motion,axis=1))
        coherent[t] = max(0.,np.linalg.norm(motion)-spread)
        steps[t] = np.median(velocity-(dst[t]-dst[t-1])[common],axis=0)
    error = np.cumsum(steps,axis=0)
    shifts = np.column_stack([motion_residual(axis,good,fps) for axis in error.T])
    active = np.convolve((coherent>.012*min(size)).astype(float),np.ones(min(5,len(valid))),mode='same')>=2
    arm,elbow = [rig.pose.bones[n+'_'+side] for n in ('Arm','Elbow')]
    for t in np.flatnonzero(valid & active):
        shift = shifts[t].copy()
        if not np.isfinite(shift).all():
            continue
        mag = np.linalg.norm(shift)
        noise = .003*min(size)
        if mag<=noise:
            continue
        shift *= min(1-noise/mag,.05*min(size)/mag)
        scene.frame_set(int(t+1))
        a,e,w = [b.head.copy() for b in (arm,elbow,wrist)]
        cam = scene.camera
        right = rig.matrix_world.to_3x3().inverted() @ cam.matrix_world.to_3x3().col[0]
        up = rig.matrix_world.to_3x3().inverted() @ cam.matrix_world.to_3x3().col[1]
        jac = np.column_stack([(pixel(w+v*.001)-pixel(w))*1000 for v in (right,up)])
        if abs(np.linalg.det(jac))<1e-5:
            continue
        dx,dy = np.linalg.solve(jac,shift)
        goal = w+right*dx+up*dy
        direction = (goal-a).normalized()
        l1,l2 = (e-a).length,(w-e).length
        reach = np.clip((goal-a).length,abs(l1-l2)+1e-5,l1+l2-1e-5)
        goal = a+direction*reach
        pole = (e-a)-direction*(e-a).dot(direction)
        if pole.length<1e-5:
            continue
        along = (reach**2+l1**2-l2**2)/(2*reach)
        bend = a+direction*along+pole.normalized()*math.sqrt(max(0,l1*l1-along*along))
        rotations = [b.matrix.to_quaternion() for b in (arm,elbow,wrist)]
        write_rotation(arm,(e-a).rotation_difference(bend-a)@rotations[0],int(t+1))
        write_rotation(elbow,(w-e).rotation_difference(goal-bend)@rotations[1],int(t+1))
        write_rotation(wrist,rotations[2],int(t+1))


def finish_hand_motion(scene, rig, tracks):
    fps = scene.render.fps/scene.render.fps_base
    frame = scene.frame_current
    try:
        for side,track in tracks.items():
            lower_departures(scene,rig,side,track,fps)
            lower_arrivals(scene,rig,side,track,fps)
            wrist_turns(scene,rig,side,track,fps)
    finally:
        scene.frame_set(frame)


def add_image_context(tracks, job):
    """Carry camera roll and face proximity with the take, including later refits."""
    face_path = job/'face_observations.npz'
    bg_path = job/'background_motion.npz'
    if bg_path.is_file():
        with np.load(bg_path) as bg:
            H = bg['image_from_reference']
            roll = np.unwrap(np.arctan2(H[:,1,0], H[:,0,0]))
            for track in tracks.values():
                if len(roll)==len(track['uv']) and np.isfinite(roll).all():
                    track['background_roll'] = roll
    if face_path.is_file():
        with np.load(face_path) as face:
            p = face['landmarks'][...,:2]
            for track in tracks.values():
                if len(p)!=len(track['uv']):
                    continue
                # Distances in face-width/height units account for portrait aspect.
                center = (p[:,234]+p[:,454])*.5
                track['face_center'] = np.where(face['valid'][:,None],(p[:,33]+p[:,263])*.5,np.nan)
                extent = np.maximum(abs(p[:,454,0]-p[:,234,0]),.001)
                height = np.maximum(abs(p[:,152,1]-p[:,10,1]),.001)
                delta = (track['uv']-center[:,None])/np.stack((extent,height),axis=1)[:,None]
                track['face_contact'] = face['valid'] & (np.linalg.norm(delta,axis=2)<.55).any(axis=1)
