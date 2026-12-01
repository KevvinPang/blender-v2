import bpy,sys,tempfile,json
from pathlib import Path
from mathutils import Matrix
sys.path.insert(0,str(Path(__file__).resolve().parent))
from presentation_camera import activate_take_camera, ensure_presentation_camera, reset_imported_navigation

scene=bpy.context.scene;source=scene.camera
for f in [1,15,30]:
    source.location=(f*.01,-3,1.6)
    source.rotation_euler=(1.3,.002*f,.1)
    source.data.lens=40+f*.1
    source.keyframe_insert('location',frame=f)
    source.keyframe_insert('rotation_euler',frame=f)
    source.data.keyframe_insert('lens',frame=f)
baseline={}
for f in range(1,31):
    scene.frame_set(f);baseline[f]=source.matrix_world.copy()
view=ensure_presentation_camera(scene)
scene.frame_set(30);bpy.context.view_layer.update()
def error(a,b):return max(abs(a[i][j]-b[i][j]) for i in range(4) for j in range(4))
assert error(view.matrix_world,baseline[30])<1e-5
assert not view.animation_data and not view.use_camera_lock_parent
area=next(a for a in bpy.context.screen.areas if a.type=='VIEW_3D')
region=next(r for r in area.regions if r.type=='WINDOW')
before=view.matrix_basis.copy()
with bpy.context.temp_override(area=area,region=region):
    result=bpy.ops.view3d.zoom(delta=1,use_cursor_init=False)
bpy.context.view_layer.update()
assert result=={'FINISHED'} and error(view.matrix_basis,before)>1e-5
assert error(source.matrix_world,baseline[30])<1e-5
view.rotation_euler.z+=.02;bpy.context.view_layer.update();offset=view.matrix_basis.copy()
for f in [1,30,7,18,1]:
    scene.frame_set(f);ensure_presentation_camera(scene);bpy.context.view_layer.update()
    assert error(view.matrix_world,baseline[f]@offset)<1e-5
    assert error(source.matrix_world,baseline[f])<1e-5
    assert view.data==source.data
with tempfile.TemporaryDirectory() as directory:
    saved=str(Path(directory)/'camera.blend')
    bpy.ops.wm.save_as_mainfile(filepath=saved)
    bpy.ops.wm.open_mainfile(filepath=saved)
    scene=bpy.context.scene;view=scene.camera
    for f in [30,1,15]:
        scene.frame_set(f);bpy.context.view_layer.update()
        assert error(view.matrix_world,baseline[f]@offset)<1e-5
    source=view.parent
    marker=scene.timeline_markers.new('previous shot',frame=1)
    marker.camera=source
    view.keyframe_insert('location',frame=1)
    view.delta_location.z=.3
    view.keyframe_insert('delta_location',frame=15)
    reset_imported_navigation(view)
    activate_take_camera(scene,view)
    for f in [1,15,30]:
        scene.frame_set(f);bpy.context.view_layer.update()
        assert scene.camera==view and marker.camera==view and not view.animation_data
        assert error(view.matrix_world,baseline[f])<1e-5
print('PRESENTATION_CAMERA_TESTS_PASS native zoom, animated translation/rotation/lens, offset, scrub, reload')
