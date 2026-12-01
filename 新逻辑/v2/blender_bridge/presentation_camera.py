"""An unkeyed native navigation camera above the baked shot transform."""
import bpy
from mathutils import Matrix


def activate_take_camera(scene, camera):
    scene.camera = camera
    for marker in scene.timeline_markers:
        if marker.camera:
            marker.camera = camera


def reset_imported_navigation(view):
    """Older packages may contain a keyed or static manual framing offset."""
    if not view.get('mocap_v2_navigation_view'):
        return
    view.animation_data_clear()
    view.constraints.clear()
    view.delta_location = (0., 0., 0.)
    view.delta_rotation_euler = (0., 0., 0.)
    view.delta_rotation_quaternion = (1., 0., 0., 0.)
    view.delta_scale = (1., 1., 1.)
    view.matrix_parent_inverse = Matrix.Identity(4)
    view.matrix_basis = Matrix.Identity(4)


def ensure_presentation_camera(scene):
    source=scene.camera
    if source.get('mocap_v2_navigation_view'):
        view=source
    else:
        # Do not reuse the previous shot's child: its offset may be unrelated
        # to the already calibrated shot that is being delivered.
        view=bpy.data.objects.new('相机V2 · 视图微调',source.data)
        scene.collection.objects.link(view)
        view.parent=source
        view.matrix_parent_inverse=Matrix.Identity(4)
        view.matrix_basis=Matrix.Identity(4)
        view['mocap_v2_navigation_view']=True
        view['mocap_distance_source']=source
        view['mocap_native_camera_navigation']=True
        view['character_director_camera']=True
        source['character_director_camera']=True
        source.name='V2 运镜轨迹（自动）'
    view.use_camera_lock_parent=False
    view.lock_location=(False,False,False)
    view.lock_rotation=(False,False,False)
    scene['MocapCameraDistanceEnabled']=True
    scene['MocapCameraDistanceView']=view
    activate_take_camera(scene, view)
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type!='VIEW_3D':continue
                space.use_local_camera=False;space.camera=view
                space.lock_camera=True
                space.region_3d.view_perspective='CAMERA'
    return view
