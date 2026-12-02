"""Place the final articulated hand on its measured image rays at a frame edge."""
import bpy
import numpy as np
from calibrated_bridge import key_quat
from hand_refinement import STEMS, between, intrinsics, unit
from mathutils import Matrix


def attach_boxes(tracks, fingers, image_scale=1., image_offset=(0.,0.)):
    boxes = fingers['boxes_uv'].copy()
    if boxes.shape != (*fingers['valid'].shape,4):
        raise ValueError('HaMeR boxes do not match hand observations')
    boxes[~fingers['valid'].astype(bool)] = np.nan
    for i,side in enumerate(('L','R')):
        if side in tracks:
            tracks[side]['hamer_box_uv'] = boxes[:,i]
            tracks[side]['box_image_transform'] = np.array([image_scale,*image_offset])


def box_targets(track, fps):
    """Estimate the landmark extent inside a detector box across brief observation gaps."""
    boxes = track.get('hamer_box_uv')
    if boxes is None:
        return {}
    widths = boxes[:, 2:] - boxes[:, :2]
    centers = (boxes[:, 2:] + boxes[:, :2]) / 2
    usable = np.isfinite(boxes).all(1) & (widths > .01).all(1) & track['valid']
    uv = track['uv']
    observed = track['observed'] & ~track['held']
    clean = usable & observed & np.isfinite(uv).all((1, 2))
    spans = np.ptp(uv, axis=1)
    middle = (np.min(uv, axis=1) + np.max(uv, axis=1)) / 2
    clean &= (abs(middle - centers) < .6 * widths).all(1)
    targets = {}
    ids = np.flatnonzero(clean)
    for a, b in zip(ids, ids[1:]):
        if b-a < 2 or b-a > max(3, round(.6*fps)) or not usable[a:b+1].all():
            continue
        if observed[a+1:b].any():
            continue
        size = np.sqrt(widths[a:b+1].prod(axis=1))
        if size.max() < 1.25*size.min():
            continue
        for t in range(a+1,b):
            u = (t-a)/(b-a)
            # Calibrate detector margins to the observed hand on both sides.
            ratio = (1-u)*spans[a]/widths[a] + u*spans[b]/widths[b]
            offset = (1-u)*(middle[a]-centers[a])/widths[a] + u*(middle[b]-centers[b])/widths[b]
            extent = widths[t]*np.clip(ratio, .2, 1.)
            center = centers[t]+widths[t]*offset
            ease = min(1., min(t-a,b-t)/max(1.,.05*fps))
            scale,dx,dy = track.get('box_image_transform',(1.,0.,0.))
            targets[t] = (center*scale+[dx,dy],extent*scale,ease)
    return targets


def fit_box_depth(scene, rig, tracks):
    """Move the articulated hand along camera rays while preserving limb lengths."""
    previous = {}
    counts = {}
    size = np.array([scene.render.resolution_x,scene.render.resolution_y])
    for side, track in tracks.items():
        targets = box_targets(track, scene.render.fps/scene.render.fps_base)
        counts[side] = 0
        if not targets:
            continue
        arm, elbow, wrist = [rig.pose.bones[n+'_'+side] for n in ('Arm','Elbow','Wrist')]
        digits = [[rig.pose.bones[f'{stem}{k if stem=="Thumb" else k+1}_{side}']
                   for k in range(3)] for stem,_ in STEMS]
        for t,(center,extent,ease) in targets.items():
            scene.frame_set(t+1)
            cam = np.array(scene.camera.matrix_world)
            R = cam[:3,:3] @ np.diag([1.,-1.,-1.])
            def camera(p, camera_matrix=cam, camera_rotation=R):
                return (np.array(rig.matrix_world @ p)-camera_matrix[:3,3]) @ camera_rotation
            a,e,w = [camera(b.head) for b in (arm,elbow,wrist)]
            hand = [w] + [camera(p) for chain in digits for p in
                          [chain[0].head,chain[1].head,chain[2].head,chain[2].tail]]
            points = np.array(hand)
            K = intrinsics(scene,scene.camera)
            focal, principal = K[[0,1],[0,1]], K[:2,2]
            near = max(.01,scene.camera.data.clip_start*1.1)
            if points[:,2].min() <= near:
                continue
            uv = (points[:,:2]/points[:,2:]*focal + principal)/size
            span = np.ptp(uv,axis=0)
            if np.any(span < .005):
                continue
            growth = np.sqrt(np.prod(extent/span))
            if growth <= 1.04:
                continue
            # Perspective-project the posed joints at each candidate depth.
            # This avoids treating the clipped hand box as a metric distance.
            delta = points-w
            depths = np.linspace(max(near-delta[:,2].min(), w[2]/3), w[2], 80)
            ray = (center*size-principal)/focal
            goals = depths[:,None]*np.r_[ray,1.]
            projected = goals[:,None,:]+delta
            uv = projected[:,:,:2]/projected[:,:,2:]*focal+principal
            mid = (uv.max(1)+uv.min(1))*.5
            goals[:,:2] += (center*size-mid)*depths[:,None]/focal
            projected = goals[:,None,:]+delta
            spans = np.ptp(projected[:,:,:2]/projected[:,:,2:]*focal,axis=1)/size
            upper,lower = np.linalg.norm(e-a),np.linalg.norm(w-e)
            reach = np.linalg.norm(goals-a,axis=1)
            possible = (reach < .995*(upper+lower)) & (reach > abs(upper-lower)+1e-5)
            if not possible.any():
                continue
            cost = np.mean(np.log(np.maximum(spans,.001)/extent)**2,axis=1)
            cost[~possible] = np.inf
            goal = w + ease*np.clip((growth-1)/.2,0,1)*(goals[cost.argmin()]-w)
            solve_arm(rig,arm,elbow,wrist,a,e,w,goal,R,t,previous)
            counts[side] += 1
    return counts


def solve_arm(rig,arm,elbow,wrist,a,e,w,goal,R,t,previous):
    upper,lower=np.linalg.norm(e-a),np.linalg.norm(w-e)
    direction=unit(goal-a)
    reach=np.clip(np.linalg.norm(goal-a),abs(upper-lower)+1e-5,.995*(upper+lower))
    goal=a+direction*reach
    pole=e-a-direction*((e-a)@direction)
    if np.linalg.norm(pole)<1e-6:return
    along=(upper**2-lower**2+reach**2)/(2*reach)
    bend=a+direction*along+unit(pole)*np.sqrt(max(0,upper**2-along**2))
    rotations=[np.array(rig.matrix_world.to_3x3()@b.matrix.to_3x3()) for b in (arm,elbow,wrist)]
    wanted=[between(R@(e-a),R@(bend-a))@rotations[0],
            between(R@(w-e),R@(goal-bend))@rotations[1],rotations[2]]
    for bone,rotation in zip((arm,elbow,wrist),wanted):
        bind=bone.parent.matrix.to_3x3()@bone.parent.bone.matrix_local.to_3x3().inverted()@bone.bone.matrix_local.to_3x3()
        q=(bind.inverted()@rig.matrix_world.to_3x3().inverted()@Matrix(rotation)).to_quaternion()
        if q.dot(bone.rotation_quaternion)<0:q.negate()
        key_quat(bone,q,t+1,previous)
        bpy.context.view_layer.update()


def align_parts(scene, rig, tracks):
    previous={}
    for side,track in tracks.items():
        anchors=track.get('part_anchor')
        if anchors is None:continue
        partial=np.flatnonzero(anchors>=0)
        if not len(partial):continue
        arm,elbow,wrist=[rig.pose.bones[n+'_'+side] for n in ('Arm','Elbow','Wrist')]
        digits=[[rig.pose.bones[f'{stem}{j if stem=="Thumb" else j+1}_{side}'] for j in range(3)] for stem,_ in STEMS]
        for t in range(len(anchors)):
            near=np.min(abs(partial-t))
            if near>3 or not track['valid'][t]:continue
            uv=track['uv'][t]
            wt=track['digit_weights'][t].copy() if near==0 else ((uv>=0)&(uv<=1)).all(1).astype(float)
            if not wt.any() or (near and not track['observed'][t]):continue
            scene.frame_set(t+1)
            K=intrinsics(scene,scene.camera)
            size=np.array([scene.render.resolution_x,scene.render.resolution_y])
            C=np.array(scene.camera.matrix_world)
            R=C[:3,:3]@np.diag([1.,-1.,-1.])
            def camera(p, camera_matrix=C, camera_rotation=R):
                return (np.array(rig.matrix_world@p)-camera_matrix[:3,3])@camera_rotation
            pose=[wrist.head]
            for chain in digits:pose.extend([b.head for b in chain]+[chain[-1].tail])
            pos=np.array([camera(p) for p in pose])
            offset=pos-pos[0]
            tips=np.array([4,8,12,16,20])
            separation=np.linalg.norm((uv[tips,None]-uv[tips])*size,axis=2)
            np.fill_diagonal(separation,np.inf)
            isolated=tips[(separation.min(1)>.09*min(size)) & (wt[tips]>0)]
            wt[isolated]*=30
            rays=(uv*size-K[:2,2])/K[[0,1],[0,1]]
            a,e,w=[camera(b.head) for b in (arm,elbow,wrist)]
            upper,lower=np.linalg.norm(e-a),np.linalg.norm(w-e)
            current=np.linalg.norm(w-a)
            # Preserve the current bent-arm radius when the desired ray permits it.
            z=np.linspace(max(.05,w[2]-.5*(upper+lower)),w[2]+.5*(upper+lower),121)
            xy=np.average(rays[None,:,:]*(z[:,None,None]+offset[None,:,2:])-offset[None,:,:2],axis=1,weights=wt)
            goals=np.column_stack([xy,z])
            distance=np.linalg.norm(goals-a,axis=1)
            score=abs(distance-current)+.18*abs(z-w[2])+40*np.maximum(0,distance-.975*(upper+lower))
            goal=w+(goals[score.argmin()]-w)*(1-near/4)*track['confidence'][t]
            direction=unit(goal-a)
            reach=np.clip(np.linalg.norm(goal-a),abs(upper-lower)+1e-5,.975*(upper+lower))
            goal=a+direction*reach
            solve_arm(rig,arm,elbow,wrist,a,e,w,goal,R,t,previous)
