"""Check the final arm chains in torso coordinates, independently of crop edges."""
import numpy as np

MAX_FLEX_COS = np.cos(np.deg2rad(160.))


def overflexed(poses):
    directions = unit(np.diff(poses,axis=-2))
    return np.sum(directions[...,0,:]*directions[...,1,:],axis=-1) < MAX_FLEX_COS-1e-6


def clearance(poses, width):
    # A conservative inner chest volume, excluding clothing, neck and shoulder caps.
    center = width*np.array([0., .15, -.14])
    radii = width*np.array([1., .80, 2.05])
    points = (poses-center)/radii
    starts = points[..., :-1, :]
    segments = np.diff(points, axis=-2)
    fraction = -np.sum(starts*segments, axis=-1)/np.maximum(np.sum(segments**2, axis=-1), 1e-12)
    closest = starts + np.clip(fraction, 0., 1.)[..., None]*segments
    return np.linalg.norm(closest, axis=-1).min(axis=-1)


def unit(v):
    return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)


def solve_chain(pose, hint, width, sign, previous):
    shoulder, elbow, wrist = pose
    upper, lower = np.linalg.norm(np.diff(pose, axis=0), axis=1)
    # Search the elbow circle with fixed wrist first. If the wrist itself is
    # inside the torso, move it forward only as far as needed for a solution.
    angles = np.arange(72)*2*np.pi/72
    for advance in np.arange(0., 2.01, .10):
        target = wrist + np.array([0., -advance*width, 0.])
        ray = unit(target-shoulder)
        if np.linalg.norm(ray)<.5:
            ray = np.array([0.,-1.,0.])
        minimum = np.sqrt(upper**2+lower**2+2*upper*lower*MAX_FLEX_COS)
        reach = np.clip(np.linalg.norm(target-shoulder), minimum, upper+lower-1e-6)
        along = (upper**2-lower**2+reach**2)/(2*reach)
        axis = hint-shoulder
        pole = unit(axis-ray*np.dot(ray,axis))
        if np.linalg.norm(pole)<.5:
            pole = unit(np.cross(ray, np.eye(3)[np.argmin(abs(ray))]))
        bends = np.cos(angles[:,None])*pole + np.sin(angles[:,None])*np.cross(ray,pole)
        mid = shoulder+along*ray+np.sqrt(max(0.,upper**2-along**2))*bends
        candidates = np.broadcast_to(pose,(len(mid),3,3)).copy()
        candidates[:,1] = mid
        candidates[:,2] = shoulder+reach*ray
        feasible = clearance(candidates,width)>=1.
        if feasible.any():
            score = np.linalg.norm(mid-hint,axis=1)
            if previous is not None:
                score += .45*np.linalg.norm(mid-previous,axis=1)
            return candidates[np.argmin(np.where(feasible,score,np.inf))]
    a = shoulder+upper*unit(np.array([sign*.25,0.,-1.]))
    return np.array([shoulder,a,a+lower*unit(np.array([sign*.15,-.3,-1.]))])


def plan_repairs(poses, width, side, observed, fps):
    sign = 1 if side=='L' else -1
    shoulder, elbow, wrist = poses.transpose(1,0,2)
    upper = np.linalg.norm(elbow-shoulder,axis=1)
    lower = np.linalg.norm(wrist-elbow,axis=1)
    step = np.linalg.norm(np.diff(elbow-shoulder,axis=0,prepend=(elbow-shoulder)[:1]),axis=1)
    hard = (clearance(poses,width)<.97) | overflexed(poses)
    # Only reject an unsupported temporal jump. A real cross-body reach can
    # move the elbow inwards while leaving the forearm in front of the torso.
    reversed_arm = ((wrist[:,1]-elbow[:,1]>.18*lower) &
                    (wrist[:,2]<elbow[:,2]) & (sign*elbow[:,0]<1.12*width))
    suspect = ~observed & (reversed_arm | hard)
    jumps = (step*fps>upper*10.) & ~observed
    bad = hard.copy()
    for left,right in np.flatnonzero(np.diff(np.r_[False,suspect,False])).reshape(-1,2):
        if np.any(jumps[left:min(len(poses),right+1)]):
            bad[left:right]=True
    result = poses.copy()
    for left,right in np.flatnonzero(np.diff(np.r_[False,bad,False])).reshape(-1,2):
        first = max(0,left-1)
        last = min(len(poses)-1,right)
        neutral = np.array([[sign*.20,-.06,-1.],[sign*.13,-.30,-1.]])
        start = unit(np.diff(poses[first],axis=0)) if left else unit(neutral)
        end = unit(np.diff(poses[last],axis=0)) if right<len(poses) else unit(neutral)
        for t in range(left,right):
            u = (t-first)/max(1,last-first)
            directions = unit((1-u)*start+u*end)
            guess = poses[t].copy()
            hint = shoulder[t]+upper[t]*directions[0]
            if not observed[t]:
                guess[1] = hint
                guess[2] = hint+lower[t]*directions[1]
            # Keep original lengths even for opposing interpolation endpoints.
            if observed[t] or clearance(guess,width)<1. or overflexed(guess) or np.min(np.linalg.norm(directions,axis=1))<.9:
                lengths_pose = poses[t].copy()
                if not observed[t] and np.min(np.linalg.norm(directions,axis=1))>.9:
                    lengths_pose = guess
                guess = solve_chain(lengths_pose,hint,width,sign,result[t-1,1] if t else None)
            result[t]=guess
    return result,bad


def enforce(scene,rig,tracks):
    from mathutils import Vector
    from hand_motion_finish import write_rotation
    torso = rig.pose.bones['UpperBody2']
    bones = {side: [rig.pose.bones[n+'_'+side] for n in ('Arm','Elbow','Wrist')]
             for side in ('L','R')}
    count = int(rig.get('mocap_v2_frame_count',scene.frame_end))
    if tracks:
        count = max(count,len(next(iter(tracks.values()))['valid']))
    poses = {side:np.empty((count,3,3)) for side in bones}
    frame = scene.frame_current
    def body_rotation():
        return torso.matrix.to_quaternion()@torso.bone.matrix_local.to_quaternion().inverted()
    try:
        for t in range(count):
            scene.frame_set(t+1)
            inv = body_rotation().inverted()
            for side,chain in bones.items():
                poses[side][t] = [inv@(b.head-torso.head) for b in chain]
        report = {}
        for side,chain in bones.items():
            track = tracks.get(side,{})
            observed = np.zeros(count,bool)
            for key in ('observed','elbow_visible','flow_supported'):
                if key in track: observed[:len(track[key])] |= track[key]
            if 'part_anchor' in track: observed[:len(track['part_anchor'])] |= track['part_anchor']>=0
            width = abs(chain[0].bone.head_local.x-torso.bone.head_local.x)
            corrected,bad = plan_repairs(poses[side],width,side,observed,
                                         scene.render.fps/scene.render.fps_base)
            report[side]=[int(t+1) for t in np.flatnonzero(bad)]
            for t in np.flatnonzero(bad):
                f=int(t+1)
                scene.frame_set(f)
                body=body_rotation()
                hand=chain[2].matrix.to_quaternion()
                for i,bone in enumerate(chain[:2]):
                    current=chain[i+1].head-bone.head
                    direction=body@Vector(corrected[t,i+1]-corrected[t,i])
                    write_rotation(bone,current.rotation_difference(direction)@bone.matrix.to_quaternion(),f)
                if observed[t]:
                    write_rotation(chain[2],hand,f)
        return report
    finally:
        scene.frame_set(frame)
