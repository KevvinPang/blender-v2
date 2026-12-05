"""Reveal and select the editable FK controls for an MMR rig."""

import bpy

from . import compat, mapping


MOCAP_COLLECTION = '动捕 FK 微调'
FK_COLLECTIONS = (
    'Root', 'Torso', 'Torso (Tweak)', 'Fingers',
    'Arm.L (FK)', 'Arm.R (FK)', 'Arm.L (Tweak)', 'Arm.R (Tweak)',
    'Leg.L (FK)', 'Leg.R (FK)', 'Leg.L (Tweak)', 'Leg.R (Tweak)',
)


def reveal_controls(rig):
    if not mapping.is_mmr(rig):
        return False

    rig.hide_viewport = False
    rig.hide_select = False
    rig.show_in_front = True

    collections = getattr(rig.data, 'collections_all', None)
    if collections is not None:
        custom = collections.get(MOCAP_COLLECTION)
        names = set(FK_COLLECTIONS)
        if custom:
            names.add(MOCAP_COLLECTION)
            names.update(collection.name for bone in custom.bones
                         for collection in bone.collections)
        for name in sorted(names):
            collection = collections.get(name)
            if collection is None:
                continue
            collection.is_visible = True
            for bone in collection.bones:
                bone.hide = False
                bone.hide_select = False
        return True

    # Blender 3.6 and earlier use bone layers instead of named collections.
    if hasattr(rig.data, 'layers'):
        control_names = {'root', 'torso', 'spine_fk', 'neck', 'head'}
        control_names.update(
            f'{name}.{side}'
            for side in 'LR'
            for name in ('shoulder', 'upper_arm_fk', 'forearm_fk', 'hand_fk',
                         'thigh_fk', 'shin_fk', 'foot_fk', 'toe')
        )
        control_names.update(
            f'{finger}.{index:02d}.{side}'
            for side in 'LR'
            for finger in ('thumb', 'f_index', 'f_middle', 'f_ring', 'f_pinky')
            for index in range(1, 4)
        )
        visible_layers = {
            index
            for bone in rig.data.bones
            if bone.name in control_names
            for index, visible in enumerate(bone.layers)
            if visible
        }
        for index in visible_layers:
            rig.data.layers[index] = True
        for bone in rig.data.bones:
            if bone.name in control_names:
                bone.hide = False
    return True


def direct_pose_bones(cfg):
    """A take may drive the upper body directly while MMR still drives the legs."""
    if not cfg or cfg.mode != 'EXISTING' or not cfg.deform or cfg.deform.type != 'ARMATURE':
        return []
    roles = {e.source: e.target for e in cfg.bone_map}
    requested = cfg.mapping_filter.strip()
    bones = []
    for pb in cfg.deform.pose.bones:
        links = [c for c in pb.constraints if c.type == 'COPY_TRANSFORMS'
                 and c.target == cfg.target and c.subtarget in cfg.target.pose.bones]
        if links and all(c.mute or c.influence == 0 for c in links):
            bones.append(pb)
    requested = roles.get(requested, requested)
    focus = {requested} if requested in roles.values() else {'hand_fk.L', 'hand_fk.R'}
    return bones if any(roles.get(pb.name) in focus for pb in bones) else []


def activate_in_view(window, area, rig):
    from . import selected_settings
    if area.type != 'VIEW_3D' or not mapping.is_mmr(rig):
        return False

    view_layer = window.view_layer
    viewport = area.spaces.active
    controller = rig
    cfg = selected_settings(window.scene)
    direct = direct_pose_bones(cfg) if cfg and cfg.target == controller else []
    if direct:
        rig = cfg.deform
    if rig.name not in view_layer.objects:
        return False
    if direct:
        rig.hide_viewport = False
        rig.hide_select = False
        rig.show_in_front = True
        collections = getattr(rig.data, 'collections', None)
        if collections is not None:
            group = collections.get(MOCAP_COLLECTION) or collections.new(MOCAP_COLLECTION)
            for pb in direct:
                group.assign(pb)
            group.is_visible = True
            group.is_solo = True
        for pb in direct:
            pb.bone.hide = False
            pb.bone.hide_select = False
            if hasattr(pb, 'hide'):
                pb.hide = False
    else:
        reveal_controls(rig)
    if rig.hide_get(view_layer=view_layer):
        rig.hide_set(False, view_layer=view_layer)

    # Local View has its own object membership, independent of bone visibility.
    if viewport.local_view and not rig.local_view_get(viewport):
        rig.local_view_set(viewport, True)
    viewport.show_object_viewport_armature = True
    viewport.show_object_select_armature = True
    overlay = viewport.overlay
    overlay.show_overlays = True
    overlay.show_bones = True

    previous = view_layer.objects.active
    if direct and previous == controller and previous.mode == 'POSE':
        with bpy.context.temp_override(window=window, area=area):
            bpy.ops.object.mode_set(mode='OBJECT')
    for obj in view_layer.objects:
        if obj.select_get(view_layer=view_layer):
            obj.select_set(False, view_layer=view_layer)
    rig.select_set(True, view_layer=view_layer)
    view_layer.objects.active = rig

    region = next((region for region in area.regions if region.type == 'WINDOW'), None)
    if region is None:
        return False

    with bpy.context.temp_override(
            window=window, area=area, region=region,
            active_object=rig, object=rig):
        if rig.mode != 'POSE':
            bpy.ops.object.mode_set(mode='POSE')

    if direct and controller.name in view_layer.objects:
        if viewport.local_view:
            controller.local_view_set(viewport, False)
        else:
            controller.hide_set(True, view_layer=view_layer)
    for pose_bone in rig.pose.bones:
        compat.set_selected(pose_bone, False)
    if direct:
        edit_name = next((e.source for e in cfg.bone_map if e.target == cfg.mapping_filter), '')
        active = next((pb.bone for pb in direct if pb.name == edit_name), direct[0].bone)
    else:
        active = next((rig.data.bones.get(name) for name in
                   ('spine_fk', 'torso', 'hand_fk.L')
                   if rig.data.bones.get(name) and not rig.data.bones[name].hide), None)
    if active:
        compat.set_selected(rig.pose.bones[active.name], True)
        rig.data.bones.active = active
    view_layer.update()
    area.tag_redraw()
    return rig.visible_get(view_layer=view_layer, viewport=viewport)
