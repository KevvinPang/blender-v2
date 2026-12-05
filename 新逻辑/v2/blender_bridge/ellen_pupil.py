"""Optical calibration for Ellen's school-uniform eye atlas on the maid rig."""
import bpy
import numpy as np
from mathutils import Vector


# Centres of the painted dark pupils in the 2048-square face atlas, from top left.
PUPIL_PIXELS = {'R': (1904.13, 1887.89), 'L': (1623.67, 1888.84)}
# Intersect the reference lens-to-painted-pupil ray with the fitted sclera
# depth, measured for each eye in the approved neutral pose. Store fractions
# of the rest lid spans so this asset calibration is independent of the take.
CONTACT_IN_LIDS = {'R': (.63241, .54522), 'L': (.60759, .54998)}


def build_profile(scene, rig):
    head = rig.data.bones['Head']
    for mesh in scene.objects:
        if mesh.type != 'MESH' or mesh.find_armature() != rig:
            continue
        data = mesh.data
        iris = {i for i, m in enumerate(data.materials) if m and
                m.name.rsplit('.', 1)[0].strip() == '艾莲校服 Expression | 目'}
        white = {i for i, m in enumerate(data.materials) if m and
                 m.name.split('|')[-1].strip().split('.')[0] == '白目'}
        if not iris or not white or not data.uv_layers.active:
            continue
        to_rig = rig.matrix_world.inverted_safe() @ mesh.matrix_world
        surface = {i for p in data.polygons if p.material_index in white for i in p.vertices}
        data.calc_loop_triangles()
        triangles = [t for t in data.loop_triangles if t.material_index in iris]
        uv = data.uv_layers.active.data
        posed = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
        if len(posed.data.vertices) != len(data.vertices):
            continue
        profile = {}
        for side, prefix in [('R', 'eyeRt'), ('L', 'eyeLf')]:
            eye = rig.pose.bones['Eye_' + side]
            group = mesh.vertex_groups.get(eye.name)
            lids = [rig.data.bones.get(prefix + k + 'Joint') for k in ('01','05','03','07')]
            if group is None or any(b is None for b in lids):
                break
            px, py = PUPIL_PIXELS[side]
            uv_point = [(px + .5)/2048, 1 - (py + .5)/2048, 1.]
            for tri in triangles:
                if not all(any(g.group == group.index and g.weight > .95 for g in data.vertices[i].groups)
                           for i in tri.vertices):
                    continue
                matrix = np.array([(*uv[i].uv, 1.) for i in tri.loops]).T
                if abs(np.linalg.det(matrix)) < 1e-10:
                    continue
                weights = np.linalg.solve(matrix, uv_point)
                if min(weights) < -1e-5:
                    continue
                painted = sum((posed.data.vertices[i].co * float(w) for i,w in zip(tri.vertices, weights)), Vector())
                pupil = eye.bone.matrix_local @ eye.matrix.inverted_safe() @ (to_rig @ painted)
                break
            else:
                break
            points = [to_rig @ data.vertices[i].co for i in surface]
            points = np.unique([list(v) for v in points if (v.x-head.head_local.x)*eye.bone.head_local.x > 0],axis=0)
            if len(points) < 6:
                break
            system = np.column_stack((2 * points, np.ones(len(points))))
            sphere, _, rank, _ = np.linalg.lstsq(system, (points**2).sum(axis=1), rcond=None)
            if rank < 4:
                break
            centre = Vector(sphere[:3])
            radius = float(np.median(np.linalg.norm(points - sphere[:3], axis=1)))
            inner, outer, upper, lower = [b.head_local for b in lids]
            inward, downward = CONTACT_IN_LIDS[side]
            centre.x = outer.lerp(inner, inward).x
            centre.z = upper.lerp(lower, downward).z
            profile[side] = (pupil - eye.bone.head_local, centre, radius)
        if len(profile) == 2:
            return profile
    return {}


def pupil_direction(pivot, lever, centre, radius, lens, target):
    """Aim the painted point on its bone orbit at the optical pupil's projection."""
    optical_pupil = centre + (target - centre).normalized() * radius
    ray = (optical_pupil - lens).normalized()
    closest = lens + ray * (pivot - lens).dot(ray) - pivot
    height = max(0., lever.length_squared - closest.length_squared) ** .5
    return (closest - ray * height).normalized()
