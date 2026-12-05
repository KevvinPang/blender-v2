"""Infer optical centres from the rest mesh, independently of character and UV atlas."""
import re
import numpy as np
from mathutils import Vector


def material_role(material):
    if material is None:
        return None
    label = material.get('original_material') or material.name.rsplit('|', 1)[-1]
    words = re.sub(r'\.\d+$', '', str(label).strip().lower())
    tokens = set(re.split(r'[^\w]+|_', words))
    if words in ('目白', '白目', '眼白') or tokens & {'sclera', 'eyewhite'}:
        return 'white'
    if words in ('目', '瞳', '虹膜', '瞳孔') or tokens & {'iris', 'pupil'}:
        return 'iris'
    return None


def build_profile(scene, rig, eyes, forward):
    centres = {}
    whites = []
    for mesh in scene.objects:
        if mesh.type != 'MESH' or mesh.find_armature() != rig:
            continue
        data = mesh.data
        roles = [material_role(m) for m in data.materials]
        if not any(roles):
            continue
        transform = rig.matrix_world.inverted_safe() @ mesh.matrix_world
        white = {i for p in data.polygons if roles[p.material_index] == 'white' for i in p.vertices}
        whites.extend(transform @ data.vertices[i].co for i in white)
        if 'iris' not in roles:
            continue
        data.calc_loop_triangles()
        iris = [t for t in data.loop_triangles if roles[t.material_index] == 'iris']
        for side, eye in eyes.items():
            group = mesh.vertex_groups.get(eye.name)
            if group is None:
                continue
            centre, area = centres.get(side, (Vector(), 0.))
            for tri in iris:
                if all(any(g.group == group.index and g.weight > .95 for g in data.vertices[i].groups)
                       for i in tri.vertices):
                    a, b, c = [transform @ data.vertices[i].co for i in tri.vertices]
                    weight = (b-a).cross(c-a).length
                    centre += (a+b+c) * (weight / 3)
                    area += weight
            if area > 0:
                centres[side] = centre, area
    if len(centres) != 2 or not whites:
        return {}
    profile = {}
    for side, (total, area) in centres.items():
        pupil = total / area
        other = 'L' if side == 'R' else 'R'
        pivot = eyes[side].bone.head_local
        across = pivot - eyes[other].bone.head_local
        midpoint = pivot - across * .5
        points = np.unique([list(v) for v in whites if (v-midpoint).dot(across) > 0], axis=0)
        if len(points) < 6:
            return {}
        system = np.column_stack((2*points, np.ones(len(points))))
        sphere, _, rank, _ = np.linalg.lstsq(system, (points**2).sum(axis=1), rcond=None)
        if rank < 4:
            return {}
        centre = Vector(sphere[:3])
        radius = float(np.median(np.linalg.norm(points - sphere[:3], axis=1)))
        if not 0 < radius < across.length or (pupil-pivot).length < 1e-6:
            return {}
        # In a frontal rest pose the painted eye faces forward, regardless of
        # where the animator positioned its control bone.
        centre = pupil + forward * (centre-pupil).dot(forward)
        profile[side] = (pupil - pivot, centre, radius)
    return profile


def pupil_direction(pivot, lever, centre, radius, lens, target):
    optical_pupil = centre + (target - centre).normalized() * radius
    ray = (optical_pupil - lens).normalized()
    closest = lens + ray * (pivot - lens).dot(ray) - pivot
    height = max(0., lever.length_squared - closest.length_squared) ** .5
    return (closest - ray * height).normalized()
