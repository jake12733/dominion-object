# Dominion Object 후처리: 생성된 GLB -> 실제 크기·바닥 중심·LOD·여러 형식 + 미리보기
# blender -b --factory-startup --python post.py -- in.glb out_dir '{"height_m":1.2,"lod":[0.5,0.15],"formats":["glb","usdz","fbx","obj","stl"],"name":"chest"}'
import bpy, sys, os, json, math
from mathutils import Vector

a = sys.argv[sys.argv.index("--") + 1:]
src, out = a[0], a[1]
opt = json.loads(a[2]) if len(a) > 2 else {}
os.makedirs(out, exist_ok=True)
name = "".join(c for c in opt.get("name", "model") if c.isalnum() or c in "-_") or "model"

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if not meshes: raise SystemExit("DOBJ_POST_FAIL no mesh")

def bounds(objs):
    bpy.context.view_layer.update()
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    return Vector([min(p[i] for p in pts) for i in range(3)]), Vector([max(p[i] for p in pts) for i in range(3)])

# 모든 메시를 빈 부모 하나에 묶어 크기·위치를 한 번에 맞춘다
root = bpy.data.objects.new(name, None); bpy.context.scene.collection.objects.link(root)
for o in [o for o in bpy.context.scene.objects if o.parent is None and o is not root]:
    o.parent = root; o.matrix_parent_inverse = root.matrix_world.inverted()
lo, hi = bounds(meshes); size = hi - lo
target = opt.get("height_m") or opt.get("longest_m")
if target:
    k = target / (size.z if opt.get("height_m") else max(size)) if max(size) > 0 else 1
    root.scale = (k, k, k)
lo, hi = bounds(meshes)
root.location -= Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))  # 바닥 가운데를 원점에
bpy.ops.object.select_all(action="DESELECT")
for o in [root] + meshes: o.select_set(True)
bpy.context.view_layer.objects.active = root
bpy.ops.object.transform_apply(location=True, rotation=False, scale=True)
lo, hi = bounds(meshes); size = hi - lo
faces = sum(len(o.data.polygons) for o in meshes)

def export(path, fmt):
    bpy.ops.object.select_all(action="DESELECT")
    for o in [root] + meshes: o.select_set(True)
    if fmt == "glb": bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True, export_apply=True)
    elif fmt == "usdz": bpy.ops.wm.usd_export(filepath=path, selected_objects_only=True, export_materials=True)
    elif fmt == "fbx": bpy.ops.export_scene.fbx(filepath=path, use_selection=True, path_mode="COPY", embed_textures=True)
    elif fmt == "obj": bpy.ops.wm.obj_export(filepath=path, export_selected_objects=True, path_mode="COPY")
    elif fmt == "stl": bpy.ops.wm.stl_export(filepath=path, export_selected_objects=True)

made = {}
for fmt in opt.get("formats", ["glb"]):
    p = os.path.join(out, f"{name}.{fmt}")
    try: export(p, fmt); made[fmt] = os.path.getsize(p)
    except Exception as e: made[fmt] = f"fail: {e}"

# LOD: 원본은 그대로 두고 복제본을 줄여서 따로 저장
for r in opt.get("lod", []):
    dup = []
    for o in meshes:
        d = o.copy(); d.data = o.data.copy(); bpy.context.scene.collection.objects.link(d)
        m = d.modifiers.new("lod", "DECIMATE"); m.ratio = r; dup.append(d)
    bpy.ops.object.select_all(action="DESELECT")
    for d in dup: d.select_set(True)
    p = os.path.join(out, f"{name}_lod{int(r * 100)}.glb")
    bpy.ops.export_scene.gltf(filepath=p, export_format="GLB", use_selection=True, export_apply=True)
    made[f"lod{int(r * 100)}"] = os.path.getsize(p)
    for d in dup: bpy.data.objects.remove(d, do_unlink=True)

# 미리보기: 3/4 시점 한 장 (투명 배경 없이 회색 바탕)
scn = bpy.context.scene
w = bpy.data.worlds.new("w"); scn.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.18, 0.18, 0.2, 1); w.node_tree.nodes["Background"].inputs[1].default_value = 1.2
bpy.ops.object.light_add(type="SUN", rotation=(math.radians(45), 0, math.radians(30))); bpy.context.object.data.energy = 3
c = (lo + hi) / 2; r = max(size.length / 2, 0.01)
bpy.ops.object.camera_add(); cam = bpy.context.object; scn.camera = cam; cam.data.lens = 50
cam.location = c + Vector((r * 1.6, -r * 2.0, r * 1.1))
cam.rotation_euler = (c - cam.location).to_track_quat("-Z", "Y").to_euler()
scn.render.engine = "BLENDER_EEVEE"; scn.render.resolution_x = scn.render.resolution_y = 768
scn.render.filepath = os.path.join(out, f"{name}_preview.png"); bpy.ops.render.render(write_still=True)
info = {"name": name, "size_m": [round(v, 3) for v in size], "faces": faces, "files": made}
json.dump(info, open(os.path.join(out, f"{name}_info.json"), "w"), ensure_ascii=False)
print("DOBJ_POST_OK", json.dumps(info))
