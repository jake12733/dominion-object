# 자산 한 번 손질용(실행 엔진에는 Blender 없음): 성·등대 조립 GLB + 나무 빌보드(3방향 알베도 사진)
# 쓰기: blender -b --factory-startup -P blender_prep.py -- <폴리헤이븐 캐시> <작업 폴더>
import json, math, os, sys
import bpy
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scene"))
import scene as S  # v1 의 import_glb / kit_building 재사용

cache, out = sys.argv[sys.argv.index("--") + 1:][:2]
os.makedirs(out, exist_ok=True)
man = json.load(open(os.path.join(cache, "assets.json"), encoding="utf-8"))
info = {}


def only(objs):
    for o in bpy.context.scene.objects:
        o.select_set(o in objs)


# 1) 성·등대: modular_fort_01 부품으로 조립해 GLB 하나로
for kind in ("castle", "lighthouse"):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ob = S.kit_building(cache, man, kind)
    lo, hi = S.bounds(ob)
    ob.data.transform(Matrix.Translation(Vector((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]))))
    only([ob]); bpy.context.view_layer.objects.active = ob
    bpy.ops.export_scene.gltf(filepath=os.path.join(out, kind + ".glb"), export_format="GLB", use_selection=True)
    info[kind] = {"size": [round(float(hi[i] - lo[i]), 2) for i in (0, 2, 1)], "tris": S.tris(ob)}
    print("built", kind, info[kind], flush=True)

# 2) 나무 빌보드: 변종마다 0/60/120도에서 정사영, 512x1024, 배경 투명, 조명 없는 알베도(+약한 오목 그늘)
VIEWS = (0, 60, 120)
for role in ("tree", "pine"):
    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
    obs = S.import_glb(os.path.join(cache, man["models"][role]["file"]), role, join=False)
    for m in bpy.data.materials:          # Workbench '텍스처' 색은 활성 그림 노드를 씀: 기본색 그림을 활성으로
        if m.node_tree:
            b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            lk = b and b.inputs["Base Color"].links
            if lk and lk[0].from_node.type == "TEX_IMAGE":
                m.node_tree.nodes.active = lk[0].from_node
    sc.render.engine = "BLENDER_WORKBENCH"; sc.display.shading.light = "FLAT"; sc.display.shading.color_type = "TEXTURE"
    sc.display.shading.show_cavity = True; sc.display.shading.cavity_type = "WORLD"
    sc.render.film_transparent = True; sc.view_settings.view_transform = "Standard"; sc.display.render_aa = "16"
    sc.render.resolution_x, sc.render.resolution_y = 512, 1024; sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    camd = bpy.data.cameras.new("bb"); camd.type = "ORTHO"; cam = bpy.data.objects.new("bb", camd); sc.collection.objects.link(cam); sc.camera = cam
    for vi, ob in enumerate(obs):
        for o in obs:
            o.hide_render = o is not ob
        lo, hi = S.bounds(ob); h = float(hi[2] - lo[2]); d = float(max(hi[0] - lo[0], hi[1] - lo[1]))
        osz = max(h, 2 * d) * 1.02; camd.ortho_scale = osz; camd.clip_end = 1000
        for k, az in enumerate(VIEWS):
            a = math.radians(az); cam.location = (math.cos(a) * 200, math.sin(a) * 200, osz / 2)
            cam.rotation_euler = (Vector((0, 0, osz / 2)) - cam.location).to_track_quat("-Z", "Y").to_euler()
            sc.render.filepath = os.path.join(out, f"bb_{role}_{vi}_{k}.png")
            bpy.ops.render.render(write_still=True)
        info[f"{role}_{vi}"] = {"height": round(h, 2), "diam": round(d, 2), "frame": [round(osz / 2, 3), round(osz, 3)], "views": list(VIEWS)}
        print("billboard", role, vi, info[f"{role}_{vi}"], flush=True)

json.dump(info, open(os.path.join(out, "blender_prep.json"), "w"), indent=1)
print("blender_prep ok", flush=True)
