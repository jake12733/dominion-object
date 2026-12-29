# 자산 한 번 손질용(실행 엔진에는 Blender 없음): 나무 빌보드(3방향 알베도 사진) 추가분. v2 의 blender_prep.py 와 같은 규칙.
# 쓰기: blender -b --factory-startup -P blender_prep2.py -- <폴리헤이븐 캐시> <작업 폴더> broadleaf,jacaranda,deadtree,quiver,palm
# 결과: <작업 폴더>/bb_<역할>_<변종>_<k>.png, blender_prep.json 에 덧붙임(기존 항목 유지)
# 넓은 나무(폭 > 높이/2)는 정사각 1024 칸, 좁은 나무는 512x1024 칸.
import json, math, os, re, sys
import bpy, bmesh
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scene"))
import scene as S  # v1 의 import_glb 재사용

a = sys.argv[sys.argv.index("--") + 1:]
cache, out, roles = a[0], a[1], a[2].split(",")
man = json.load(open(os.path.join(cache, "assets.json"), encoding="utf-8"))
jp = os.path.join(out, "blender_prep.json"); info = json.load(open(jp)) if os.path.exists(jp) else {}
SRC = {"deadtree": "jacaranda"}          # 마른 나무 = 자카란다에서 잎을 뺀 것
LEAF = re.compile(r"leaf|leaves|twig|needle|foliage", re.I)
VIEWS = (0, 60, 120)

for role in roles:
    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
    obs = S.import_glb(os.path.join(cache, man["models"][SRC.get(role, role)]["file"]), role, join=False)
    if role == "deadtree":
        for ob in obs:
            me = ob.data; bad = {i for i, m in enumerate(me.materials) if m and LEAF.search(m.name)}
            bm = bmesh.new(); bm.from_mesh(me)
            bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index in bad], context="FACES"); bm.to_mesh(me); bm.free()
    for m in bpy.data.materials:          # Workbench '텍스처' 색은 활성 그림 노드를 씀: 기본색 그림을 활성으로
        if m.node_tree:
            b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            lk = b and b.inputs["Base Color"].links
            if lk and lk[0].from_node.type == "TEX_IMAGE":
                m.node_tree.nodes.active = lk[0].from_node
    sc.render.engine = "BLENDER_WORKBENCH"; sc.display.shading.light = "FLAT"; sc.display.shading.color_type = "TEXTURE"
    sc.display.shading.show_cavity = True; sc.display.shading.cavity_type = "WORLD"
    sc.render.film_transparent = True; sc.view_settings.view_transform = "Standard"; sc.display.render_aa = "16"
    sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA"
    camd = bpy.data.cameras.new("bb"); camd.type = "ORTHO"; cam = bpy.data.objects.new("bb", camd); sc.collection.objects.link(cam); sc.camera = cam
    for vi, ob in enumerate(obs):
        for o in obs:
            o.hide_render = o is not ob
        lo, hi = S.bounds(ob); h = float(hi[2] - lo[2]); d = float(max(hi[0] - lo[0], hi[1] - lo[1]))
        cx, cy = float(lo[0] + hi[0]) / 2, float(lo[1] + hi[1]) / 2
        if 2 * d > h:      # 넓은 나무: 정사각 칸
            sc.render.resolution_x = sc.render.resolution_y = 1024; osz = max(h, d) * 1.02; frame = [round(osz, 3), round(osz, 3)]
        else:
            sc.render.resolution_x, sc.render.resolution_y = 512, 1024; osz = max(h, 2 * d) * 1.02; frame = [round(osz / 2, 3), round(osz, 3)]
        camd.ortho_scale = osz; camd.clip_end = 1000
        for k, az in enumerate(VIEWS):
            r = math.radians(az); cam.location = (cx + math.cos(r) * 200, cy + math.sin(r) * 200, float(lo[2]) + osz / 2)
            cam.rotation_euler = (Vector((cx, cy, float(lo[2]) + osz / 2)) - cam.location).to_track_quat("-Z", "Y").to_euler()
            sc.render.filepath = os.path.join(out, f"bb_{role}_{vi}_{k}.png")
            bpy.ops.render.render(write_still=True)
        info[f"{role}_{vi}"] = {"height": round(h, 2), "diam": round(d, 2), "frame": frame, "views": list(VIEWS)}
        print("billboard", role, vi, info[f"{role}_{vi}"], flush=True)

json.dump(info, open(jp, "w"), indent=1)
print("blender_prep2 ok", flush=True)
