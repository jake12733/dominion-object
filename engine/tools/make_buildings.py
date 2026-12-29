# 마을 건물·구조물 GLB 만들기 (자산 한 번 손질용. 실행 엔진·서버에는 Blender 없음)
# 쓰기: blender -b --factory-startup -P make_buildings.py -- <캐시 폴더(D:\Dominion-tools\polyhaven)> <출력 폴더> [id,id,...]
# 모양은 이 스크립트가 만든다(CC0 로 공개). 그림은 Poly Haven CC0 텍스처 1K (https://polyhaven.com/license).
# 좌표: glTF Y 위, 앞(문·열린 쪽)은 glTF +Z (블렌더 -Y). 원점은 바닥 가운데, 땅 높이 y=0 (기초는 땅속 0.35m 까지).
# 다리는 x 축으로 놓이고 양 끝 상판이 y=0 (둑 위에 얹힘).
import bpy, bmesh, json, math, os, random, sys, urllib.request
from mathutils import Vector, Matrix

A = sys.argv[sys.argv.index("--") + 1:]
CACHE, OUT = A[0], A[1]
ONLY = set(A[2].split(",")) if len(A) > 2 and A[2] else None
os.makedirs(OUT, exist_ok=True)
UA = {"User-Agent": "DominionScene/1.0 (github.com/jake12733/dominion-object)"}
PARTS = []


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return r.read()


def tex_files(tid):
    d = os.path.join(CACHE, "textures1k", tid); os.makedirs(d, exist_ok=True); res, meta = {}, None
    for key, cands in (("diff", ("diffuse", "diff", "albedo")), ("nor", ("nor_gl",)), ("rough", ("rough",))):
        p = os.path.join(d, key + ".jpg")
        if not os.path.exists(p):
            meta = meta or {k.lower(): v for k, v in json.loads(get(f"https://api.polyhaven.com/files/{tid}")).items()}
            k = next((c for c in cands if c in meta), None)
            if not k:
                continue
            open(p, "wb").write(get(meta[k]["1k"]["jpg"]["url"]))
        res[key] = p
    return res


def material(name, tid=None, uvs=2.0, color=None, rough=0.85, metal=0.0, rot90=False, tint=None):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    m = bpy.data.materials.new(name); m.use_nodes = True; N = m.node_tree.nodes; L = m.node_tree.links
    b = N.get("Principled BSDF"); b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metal
    if color:
        b.inputs["Base Color"].default_value = (*color, 1)
    if tid:
        f = tex_files(tid)

        def img(path, cs):
            n = N.new("ShaderNodeTexImage"); n.image = bpy.data.images.load(path, check_existing=True)
            n.image.colorspace_settings.name = cs; return n
        if "diff" in f:
            c = img(f["diff"], "sRGB").outputs["Color"]
            if tint:                                          # 같은 그림을 색만 바꿔 씀(곱하기)
                mx = N.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.blend_type = "MULTIPLY"; mx.inputs[0].default_value = 1.0
                L.new(c, mx.inputs[6]); mx.inputs[7].default_value = (*tint, 1); c = mx.outputs[2]
            L.new(c, b.inputs["Base Color"])
        if "rough" in f:
            sp = N.new("ShaderNodeSeparateColor"); L.new(img(f["rough"], "Non-Color").outputs["Color"], sp.inputs["Color"])
            L.new(sp.outputs[1], b.inputs["Roughness"])
        if "nor" in f:
            nm = N.new("ShaderNodeNormalMap"); L.new(img(f["nor"], "Non-Color").outputs["Color"], nm.inputs["Color"])
            L.new(nm.outputs["Normal"], b.inputs["Normal"])
    m["uvs"] = uvs; m["rot90"] = 1 if rot90 else 0
    return m


def uv_faces(bm, me, mode="box", center=(0, 0), off=(0.0, 0.0)):
    uvl = bm.loops.layers.uv.verify(); c = Vector(center)
    for f in bm.faces:
        m = me.materials[f.material_index] if len(me.materials) else None
        s = float(m.get("uvs", 2.0)) if m else 2.0; r90 = bool(m and m.get("rot90", 0)); n = f.normal
        if mode == "cyl" and abs(n.z) < 0.7:
            a0 = math.atan2(f.calc_center_median().y - c.y, f.calc_center_median().x - c.x)
            for l in f.loops:
                p = l.vert.co; a = math.atan2(p.y - c.y, p.x - c.x)
                a = a0 + (a - a0 + math.pi) % (2 * math.pi) - math.pi
                rr = max((p.xy - c).length, 0.05); u, v = a * rr / s, p.z / s
                l[uvl].uv = (v, -u) if r90 else (u, v)
            continue
        t = Vector((0, 0, 1)).cross(n)
        if t.length < 1e-3:
            t = Vector((1, 0, 0))
        t.normalize(); b = n.cross(t)
        for l in f.loops:
            p = l.vert.co; u, v = p.dot(t) / s + off[0], p.dot(b) / s + off[1]
            l[uvl].uv = (v, -u) if r90 else (u, v)


def make(name, bm, mat, mode="box", center=(0, 0), bevel=0.0, rot=None, move=None):
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, offset_type="OFFSET", segments=1, profile=0.5, affect="EDGES", clamp_overlap=True)
    bm.normal_update()
    me = bpy.data.meshes.new(name); me.materials.append(mat)
    uv_faces(bm, me, mode, center, (random.random(), random.random()))
    if rot is not None:
        bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=rot, verts=bm.verts)
    if move is not None:
        bmesh.ops.translate(bm, vec=move, verts=bm.verts)
    bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob); PARTS.append(ob)
    return ob


def box(x0, y0, z0, x1, y1, z1, mat, bevel=0.02):
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1)
    bmesh.ops.scale(bm, vec=(abs(x1 - x0), abs(y1 - y0), abs(z1 - z0)), verts=bm.verts)
    bmesh.ops.translate(bm, vec=((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), verts=bm.verts)
    return make("box", bm, mat, bevel=min(bevel, 0.45 * min(abs(x1 - x0), abs(y1 - y0), abs(z1 - z0))))


def beam(p0, p1, w, h, mat, bevel=0.012, roll=0.0):
    p0, p1 = Vector(p0), Vector(p1); d = p1 - p0; L = d.length
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1); bmesh.ops.scale(bm, vec=(L, w, h), verts=bm.verts)
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=min(bevel, 0.4 * min(w, h)), offset_type="OFFSET", segments=1, profile=0.5, affect="EDGES", clamp_overlap=True)
    if roll:
        bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Matrix.Rotation(roll, 3, "X"), verts=bm.verts)
    q = Vector((1, 0, 0)).rotation_difference(d.normalized())
    bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=q.to_matrix(), verts=bm.verts)
    bmesh.ops.translate(bm, vec=(p0 + p1) / 2, verts=bm.verts)
    return make("beam", bm, mat)


def cyl(r, h, mat, seg=16, r2=None, rot=None, move=(0, 0, 0), caps=True):
    bm = bmesh.new(); bmesh.ops.create_cone(bm, cap_ends=caps, cap_tris=False, segments=seg, radius1=r, radius2=r if r2 is None else r2, depth=h)
    bmesh.ops.translate(bm, vec=(0, 0, h / 2), verts=bm.verts)
    return make("cyl", bm, mat, mode="cyl", rot=rot, move=move)


def tube(ro, ri, h, mat, seg=24, rot=None, move=(0, 0, 0)):
    bm = bmesh.new(); V = [[], [], [], []]
    for k in range(seg):
        a = 2 * math.pi * k / seg; c, s = math.cos(a), math.sin(a)
        for i, (r, z) in enumerate(((ro, 0), (ro, h), (ri, 0), (ri, h))):
            V[i].append(bm.verts.new((r * c, r * s, z)))
    for k in range(seg):
        j = (k + 1) % seg
        bm.faces.new((V[0][k], V[0][j], V[1][j], V[1][k])); bm.faces.new((V[2][j], V[2][k], V[3][k], V[3][j]))
        bm.faces.new((V[1][k], V[1][j], V[3][j], V[3][k])); bm.faces.new((V[0][j], V[0][k], V[2][k], V[2][j]))
    return make("tube", bm, mat, mode="cyl", rot=rot, move=move)


def prism(pts, y0, y1, mat, bevel=0.0):
    """xz 평면 다각형(반시계)을 y0..y1 로 밀어냄."""
    bm = bmesh.new(); a = [bm.verts.new((x, y0, z)) for x, z in pts]; b = [bm.verts.new((x, y1, z)) for x, z in pts]
    n = len(pts); bm.faces.new(a[::-1]); bm.faces.new(b)
    for k in range(n):
        j = (k + 1) % n; bm.faces.new((a[k], a[j], b[j], b[k]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return make("prism", bm, mat, bevel=bevel)


class Shell:
    """직사각형 집 몸통(가로 W=x, 깊이 D=y). 앞 = -y."""
    def __init__(s, W, D, x=0.0, y=0.0):
        s.W, s.D, s.x, s.y = W, D, x, y

    def wbox(s, face, u0, u1, z0, z1, d0, d1, mat, bevel=0.012):
        W, D, x, y = s.W, s.D, s.x, s.y
        if face == "front":
            return box(x + u0, y - D / 2 - d1, z0, x + u1, y - D / 2 - d0, z1, mat, bevel)
        if face == "back":
            return box(x - u1, y + D / 2 + d0, z0, x - u0, y + D / 2 + d1, z1, mat, bevel)
        if face == "left":
            return box(x - W / 2 - d1, y - u1, z0, x - W / 2 - d0, y - u0, z1, mat, bevel)
        return box(x + W / 2 + d0, y + u0, z0, x + W / 2 + d1, y + u1, z1, mat, bevel)

    def walls(s, H, mat, found=None, z0=0.0):
        box(s.x - s.W / 2, s.y - s.D / 2, z0, s.x + s.W / 2, s.y + s.D / 2, H, mat, 0.03)
        if found:
            box(s.x - s.W / 2 - 0.07, s.y - s.D / 2 - 0.07, -0.35, s.x + s.W / 2 + 0.07, s.y + s.D / 2 + 0.07, 0.32, found, 0.03)

    def roof(s, H, pitch, oh, roof, gable, ridge="x", th=0.14, cap=None):
        """박공지붕: 양쪽 판 + 박공 삼각 벽 + 용마루. 지붕 꼭대기 높이 반환."""
        p = math.radians(pitch); W, D, x, y = s.W, s.D, s.x, s.y
        half = D / 2 if ridge == "x" else W / 2; L = s.W if ridge == "x" else s.D; rh = half * math.tan(p)
        if ridge == "x":
            bm = bmesh.new(); pts = [(-half, H), (half, H), (0, H + rh)]
            a = [bm.verts.new((x - W / 2, y + py, z)) for py, z in pts]; b = [bm.verts.new((x + W / 2, y + py, z)) for py, z in pts]
            bm.faces.new(a); bm.faces.new(b[::-1])
            for k in range(3):
                j = (k + 1) % 3; bm.faces.new((a[k], a[j], b[j], b[k]))
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces); make("gable", bm, gable)
        else:
            bm = bmesh.new(); pts = [(-half, H), (half, H), (0, H + rh)]
            a = [bm.verts.new((x + px, y - D / 2, z)) for px, z in pts]; b = [bm.verts.new((x + px, y + D / 2, z)) for px, z in pts]
            bm.faces.new(a); bm.faces.new(b[::-1])
            for k in range(3):
                j = (k + 1) % 3; bm.faces.new((a[k], a[j], b[j], b[k]))
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces); make("gable", bm, gable)
        sl = (half + oh) / math.cos(p); Lr = L + 2 * oh * 0.8
        for sgn in (-1, 1):
            bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1); bmesh.ops.scale(bm, vec=(Lr, sl, th), verts=bm.verts)
            bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.02, offset_type="OFFSET", segments=1, profile=0.5, affect="EDGES", clamp_overlap=True)
            bmesh.ops.translate(bm, vec=(0, sgn * sl / 2, th / 2), verts=bm.verts)
            bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Matrix.Rotation(-sgn * p, 3, "X"), verts=bm.verts)
            if ridge == "y":
                bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, "Z"), verts=bm.verts)
            bmesh.ops.translate(bm, vec=(x, y, H + rh - 0.02), verts=bm.verts)
            make("roof", bm, roof)
        if cap:
            if ridge == "x":
                beam((x - Lr / 2, y, H + rh + th * 0.9), (x + Lr / 2, y, H + rh + th * 0.9), 0.26, 0.16, cap, roll=math.radians(45))
            else:
                beam((x, y - Lr / 2, H + rh + th * 0.9), (x, y + Lr / 2, H + rh + th * 0.9), 0.26, 0.16, cap, roll=math.radians(45))
        return H + rh

    def window(s, face, uc, zc, w, h, frame, glass, sill=None, lintel=None, shutters=None, cross=True):
        t = 0.08
        s.wbox(face, uc - w / 2, uc + w / 2, zc - h / 2, zc + h / 2, -0.04, 0.01, glass, 0)
        s.wbox(face, uc - w / 2 - t, uc - w / 2, zc - h / 2 - t, zc + h / 2 + t, -0.03, 0.06, frame)
        s.wbox(face, uc + w / 2, uc + w / 2 + t, zc - h / 2 - t, zc + h / 2 + t, -0.03, 0.06, frame)
        s.wbox(face, uc - w / 2, uc + w / 2, zc + h / 2, zc + h / 2 + t, -0.03, 0.06, frame)
        s.wbox(face, uc - w / 2, uc + w / 2, zc - h / 2 - t, zc - h / 2, -0.03, 0.06, frame)
        if cross:
            s.wbox(face, uc - 0.025, uc + 0.025, zc - h / 2, zc + h / 2, -0.01, 0.04, frame, 0.006)
            s.wbox(face, uc - w / 2, uc + w / 2, zc + h * 0.12 - 0.025, zc + h * 0.12 + 0.025, -0.01, 0.04, frame, 0.006)
        if sill:
            s.wbox(face, uc - w / 2 - 0.13, uc + w / 2 + 0.13, zc - h / 2 - t - 0.08, zc - h / 2 - t, -0.02, 0.15, sill)
        if lintel:
            s.wbox(face, uc - w / 2 - 0.22, uc + w / 2 + 0.22, zc + h / 2 + t, zc + h / 2 + t + 0.24, -0.02, 0.05, lintel)
        if shutters:
            s.wbox(face, uc - w - t - 0.02, uc - w / 2 - t - 0.02, zc - h / 2, zc + h / 2, 0.0, 0.05, shutters)
            s.wbox(face, uc + w / 2 + t + 0.02, uc + w + t + 0.02, zc - h / 2, zc + h / 2, 0.0, 0.05, shutters)

    def door(s, face, uc, w, h, leaf, frame, step=None, z0=0.0):
        t = 0.1
        s.wbox(face, uc - w / 2, uc + w / 2, z0, z0 + h, -0.06, 0.02, leaf)
        s.wbox(face, uc - w / 2 - t, uc - w / 2, z0, z0 + h + t, -0.03, 0.07, frame)
        s.wbox(face, uc + w / 2, uc + w / 2 + t, z0, z0 + h + t, -0.03, 0.07, frame)
        s.wbox(face, uc - w / 2 - t, uc + w / 2 + t, z0 + h, z0 + h + t, -0.03, 0.07, frame)
        if step:
            s.wbox(face, uc - w / 2 - 0.3, uc + w / 2 + 0.3, -0.3, z0 + 0.02, -0.02, 0.55, step, 0.02)


def chimney(x, y, w, d, z0, top, mat, cap):
    box(x - w / 2, y - d / 2, z0, x + w / 2, y + d / 2, top, mat, 0.02)
    box(x - w / 2 - 0.07, y - d / 2 - 0.07, top, x + w / 2 + 0.07, y + d / 2 + 0.07, top + 0.12, cap, 0.02)
    box(x - w / 2 + 0.12, y - d / 2 + 0.12, top + 0.12, x + w / 2 - 0.12, y + d / 2 - 0.12, top + 0.3, cap, 0.02)


def M():
    return dict(
        glass=material("glass", None, color=(0.018, 0.022, 0.026), rough=0.07),
        iron=material("iron", None, color=(0.045, 0.045, 0.045), rough=0.5, metal=1.0),
        frame=material("frame", "dark_wood", 1.0),
        door=material("door", "wooden_gate", 1.8),
        timber=material("timber", "medieval_wood", 1.2),
        stone=material("stone", "stone_wall_04", 2.4),
        rubble=material("rubble", "rustic_stone_wall", 2.6),
        found=material("found", "castle_brick_07", 2.2),
        slate=material("slate", "roof_slates_02", 1.8),
        tiles=material("tiles", "clay_roof_tiles_02", 1.6),
        plaster=material("plaster", "plastered_wall_03", 2.2),
        white=material("white", "white_plaster_rough_01", 2.2),
        planks=material("planks", "weathered_planks", 1.6),
        siding=material("siding", "weathered_plank_siding", 1.8, rot90=True),
        logs=material("logs", "wood_trunk_wall", 2.0),
        shingle=material("shingle", "roof_planks", 1.6),
        painted=material("painted", "distressed_painted_planks", 1.2),
        linen=material("linen", "rough_linen", 1.4, tint=(1.0, 0.42, 0.3)),
        thatch=material("thatch", "thatch_roof_angled", 1.5),
        hay=material("hay", "reed_roof_04", 1.0),
        cobble=material("cobble", "cobblestone_floor_04", 2.0),
        water=material("water", None, color=(0.01, 0.018, 0.02), rough=0.03),
    )


# ---------------- 건물들 ----------------
def cottage_stone(m):
    W, D, H = 8.0, 6.0, 3.0; s = Shell(W, D)
    s.walls(H, m["stone"], m["found"])
    top = s.roof(H, 40, 0.45, m["slate"], m["stone"], "x", cap=m["slate"])
    s.door("front", 0.2, 1.05, 2.05, m["door"], m["frame"], step=m["found"])
    for u in (-2.4, 2.5):
        s.window("front", u, 1.65, 0.95, 1.15, m["frame"], m["glass"], sill=m["found"], lintel=m["found"])
    for u in (-1.9, 1.9):
        s.window("back", u, 1.65, 0.95, 1.15, m["frame"], m["glass"], sill=m["found"], lintel=m["found"])
    s.window("left", 0.0, 1.7, 0.8, 1.0, m["frame"], m["glass"], sill=m["found"], lintel=m["found"])
    s.window("right", 0.9, 1.7, 0.8, 1.0, m["frame"], m["glass"], sill=m["found"], lintel=m["found"])
    s.window("right", 0.0, H + 1.0, 0.6, 0.7, m["frame"], m["glass"], sill=m["found"])
    chimney(-W / 2 + 0.75, 0.9, 0.85, 0.75, H - 0.2, top + 0.9, m["stone"], m["found"])
    return "stone cottage, slate roof"


def house_timber(m):
    W, D, H1, H2 = 9.0, 7.0, 2.8, 2.7; s = Shell(W, D)
    s.walls(H1, m["stone"], m["found"])
    u = Shell(W + 0.3, D + 0.5); box(-u.W / 2, -u.D / 2, H1, u.W / 2, u.D / 2, H1 + H2, m["plaster"], 0.02)
    box(-u.W / 2 - 0.06, -u.D / 2 - 0.06, H1 - 0.12, u.W / 2 + 0.06, u.D / 2 + 0.06, H1 + 0.14, m["timber"], 0.02)
    top = u.roof(H1 + H2, 47, 0.45, m["tiles"], m["plaster"], "x", cap=m["tiles"])
    z0, z1 = H1 + 0.14, H1 + H2
    for face, half in (("front", u.W / 2), ("back", u.W / 2), ("left", u.D / 2), ("right", u.D / 2)):
        posts = [-half + 0.1, half - 0.1] + ([-1.6, 1.6] if half > 4 else [0.0])
        for pu in posts:
            u.wbox(face, pu - 0.1, pu + 0.1, z0, z1, -0.01, 0.06, m["timber"])
        u.wbox(face, -half, half, z1 - 0.18, z1, -0.01, 0.06, m["timber"])
        u.wbox(face, -half, half, z0 + 0.75, z0 + 0.9, -0.01, 0.05, m["timber"])
    for face, half in (("front", u.W / 2), ("back", u.W / 2)):
        for sx in (-1, 1):                                   # 모서리 버팀대(대각)
            a, b = sx * (half - 0.1), sx * (half - 1.3)
            yy = -u.D / 2 - 0.035 if face == "front" else u.D / 2 + 0.035
            xa, xb = (a, b) if face == "front" else (-a, -b)
            beam((xa, yy, z0 + 0.05), (xb, yy, z1 - 0.2), 0.16, 0.06, m["timber"])
    for uc in (-3.0, 0.0, 3.0):
        u.window("front", uc, z0 + 1.35, 0.85, 1.0, m["frame"], m["glass"])
        u.window("back", uc, z0 + 1.35, 0.85, 1.0, m["frame"], m["glass"])
    for uc in (-1.5, 1.5):
        u.window("left", uc, z0 + 1.35, 0.8, 1.0, m["frame"], m["glass"]); u.window("right", uc, z0 + 1.35, 0.8, 1.0, m["frame"], m["glass"])
    s.door("front", -2.2, 1.1, 2.1, m["door"], m["frame"], step=m["found"])
    for uc in (0.6, 2.9):
        s.window("front", uc, 1.55, 1.0, 1.1, m["frame"], m["glass"], sill=m["found"], lintel=m["timber"])
    for uc in (-2.5, 0.0, 2.5):
        s.window("back", uc, 1.55, 0.9, 1.0, m["frame"], m["glass"], sill=m["found"])
    chimney(W / 2 - 1.2, 1.4, 0.8, 0.8, H1 + H2 - 0.2, top + 0.8, m["found"], m["stone"])
    return "two-storey half-timbered house, clay tile roof"


def house_plaster(m):
    W, D, H = 7.0, 6.0, 3.3; s = Shell(W, D)
    s.walls(H, m["white"], m["stone"])
    top = s.roof(H, 26, 0.4, m["tiles"], m["white"], "x", cap=m["tiles"])
    s.door("front", 0.0, 1.0, 2.1, m["painted"], m["frame"], step=m["stone"])
    for uc in (-2.2, 2.2):
        s.window("front", uc, 1.7, 0.85, 1.1, m["frame"], m["glass"], sill=m["stone"], shutters=m["painted"])
    for uc in (-1.6, 1.6):
        s.window("back", uc, 1.7, 0.85, 1.1, m["frame"], m["glass"], sill=m["stone"], shutters=m["painted"])
    for f in ("left", "right"):
        s.window(f, 0.0, 1.7, 0.8, 1.0, m["frame"], m["glass"], sill=m["stone"], shutters=m["painted"])
    chimney(1.6, 1.2, 0.6, 0.6, H - 0.2, top + 0.6, m["white"], m["tiles"])
    return "whitewashed village house, clay tile roof, shutters"


def cabin_log(m):
    W, D, H = 6.0, 5.0, 2.7; s = Shell(W, D, 0, 0.6)
    s.walls(H, m["logs"], m["stone"])
    for cx in (-W / 2, W / 2):
        for cy in (0.6 - D / 2, 0.6 + D / 2):
            box(cx - 0.17, cy - 0.17, 0, cx + 0.17, cy + 0.17, H + 0.1, m["logs"], 0.05)
    top = s.roof(H, 35, 0.55, m["shingle"], m["logs"], "x", cap=m["shingle"])
    py = 0.6 - D / 2
    box(-W / 2 - 0.2, py - 1.9, -0.3, W / 2 + 0.2, py, 0.32, m["planks"], 0.02)                   # 툇마루
    for px in (-W / 2, W / 2):
        beam((px, py - 1.75, 0.32), (px, py - 1.75, 2.35), 0.16, 0.16, m["timber"])
    beam((-W / 2 - 0.3, py - 1.75, 2.35), (W / 2 + 0.3, py - 1.75, 2.35), 0.18, 0.18, m["timber"])
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1); pl = 2.2
    bmesh.ops.scale(bm, vec=(W + 0.8, pl, 0.1), verts=bm.verts); bmesh.ops.translate(bm, vec=(0, -pl / 2, 0), verts=bm.verts)
    bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Matrix.Rotation(-math.radians(14), 3, "X"), verts=bm.verts)
    bmesh.ops.translate(bm, vec=(0, py + 0.05, 2.95), verts=bm.verts); make("porchroof", bm, m["shingle"], bevel=0.015)
    s.door("front", 0.0, 1.0, 2.0, m["door"], m["frame"], z0=0.32)
    for uc in (-1.8, 1.8):
        s.window("front", uc, 1.6, 0.8, 0.9, m["frame"], m["glass"])
    s.window("left", 0.0, 1.6, 0.7, 0.8, m["frame"], m["glass"]); s.window("back", 0.0, 1.6, 0.8, 0.9, m["frame"], m["glass"])
    chimney(W / 2 - 0.5, 1.2, 0.7, 0.7, H - 0.2, top + 0.7, m["rubble"], m["stone"])
    return "log cabin with porch"


def barn(m):
    W, D, H = 8.0, 12.0, 4.2; s = Shell(W, D)
    s.walls(H, m["siding"], m["rubble"])
    s.roof(H, 42, 0.5, m["shingle"], m["siding"], "y", cap=m["shingle"])
    for sx in (-1, 1):                                          # 큰 두 짝 문 + X 버팀
        x0, x1 = sx * 0.05, sx * 1.75
        s.wbox("front", min(x0, x1), max(x0, x1), 0.0, 3.2, -0.04, 0.05, m["planks"])
        a, b = min(x0, x1) + 0.08, max(x0, x1) - 0.08
        beam((a, -D / 2 - 0.08, 0.15), (b, -D / 2 - 0.08, 3.05), 0.14, 0.05, m["timber"])
        beam((b, -D / 2 - 0.08, 0.15), (a, -D / 2 - 0.08, 3.05), 0.14, 0.05, m["timber"])
        for zz in (0.08, 1.6, 3.12):
            s.wbox("front", a - 0.08, b + 0.08, zz - 0.07, zz + 0.07, 0.04, 0.1, m["timber"])
    s.wbox("front", -1.9, 1.9, 3.2, 3.35, -0.03, 0.08, m["timber"])
    s.wbox("front", -0.8, 0.8, 4.6, 5.9, -0.04, 0.05, m["planks"])                                # 건초 문
    s.wbox("front", -0.9, 0.9, 5.9, 6.02, -0.03, 0.08, m["timber"])
    beam((0, -D / 2 - 0.6, 6.4), (0, -D / 2 + 0.2, 6.4), 0.14, 0.14, m["timber"])
    for f in ("left", "right"):
        for uc in (-3.5, 0.0, 3.5):
            s.window(f, uc, 2.6, 0.9, 0.7, m["frame"], m["glass"], cross=False)
    s.door("left", -4.8, 1.0, 2.0, m["planks"], m["timber"])
    return "wooden barn with big double doors"


def shed(m):
    W, D, H = 3.0, 2.5, 2.1; s = Shell(W, D)
    s.walls(H, m["planks"], m["rubble"])
    s.roof(H, 24, 0.3, m["shingle"], m["planks"], "x", th=0.1)
    s.door("front", 0.4, 0.9, 1.85, m["door"], m["frame"])
    s.window("left", 0.0, 1.45, 0.5, 0.45, m["frame"], m["glass"], cross=False)
    return "small wooden tool shed"


def market_stall(m):
    W, D = 3.0, 1.9
    box(-1.35, -0.75, 0.0, 1.35, 0.1, 0.92, m["planks"], 0.02)
    box(-1.45, -0.85, 0.92, 1.45, 0.15, 0.98, m["timber"], 0.015)
    for x, y, h in ((-1.4, -0.85, 2.25), (1.4, -0.85, 2.25), (-1.4, 0.85, 2.6), (1.4, 0.85, 2.6)):
        beam((x, y, 0.0), (x, y, h), 0.1, 0.1, m["timber"])
    beam((-1.5, -0.85, 2.2), (1.5, -0.85, 2.2), 0.1, 0.1, m["timber"]); beam((-1.5, 0.85, 2.55), (1.5, 0.85, 2.55), 0.1, 0.1, m["timber"])
    ang = math.atan2(0.45, 2.1); bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1)
    bmesh.ops.scale(bm, vec=(3.4, 2.5, 0.03), verts=bm.verts)
    bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Matrix.Rotation(ang, 3, "X"), verts=bm.verts)   # 뒤(+y)가 높고 앞이 낮게
    bmesh.ops.translate(bm, vec=(0, -0.05, 2.43), verts=bm.verts); make("canopy", bm, m["linen"])
    box(-1.7, -1.33, 1.95, 1.7, -1.29, 2.2, m["linen"], 0.0)
    for k, x in enumerate((-0.9, -0.1, 0.7)):
        box(x - 0.28, -0.55, 0.98, x + 0.28, -0.1, 1.22 + 0.04 * k, m["planks"], 0.015)
    return "wooden market stall with linen canopy"


def well(m):
    tube(0.82, 0.6, 0.85, m["rubble"], 28, move=(0, 0, -0.1))
    tube(0.88, 0.56, 0.1, m["found"], 28, move=(0, 0, 0.75))
    cyl(0.6, 0.05, m["water"], 24, move=(0, 0, 0.25), caps=True)
    for x in (-0.78, 0.78):
        beam((x, 0, 0.6), (x, 0, 2.15), 0.13, 0.13, m["timber"])
    cyl(0.07, 1.7, m["timber"], 10, rot=Matrix.Rotation(math.pi / 2, 3, "Y"), move=(-0.85, 0, 1.65))
    beam((0.85, 0, 1.65), (1.05, 0, 1.65), 0.04, 0.04, m["iron"], 0.004); beam((1.05, 0, 1.65), (1.05, 0, 1.4), 0.04, 0.04, m["iron"], 0.004)
    cyl(0.012, 0.42, m["iron"], 6, move=(0, 0, 1.2))
    cyl(0.15, 0.25, m["planks"], 14, r2=0.17, move=(0, 0, 0.95))
    s = Shell(1.9, 1.2); s.roof(2.15, 35, 0.12, m["shingle"], m["timber"], "x", th=0.08)
    return "stone well with roof, crank and bucket"


def fence(m):
    rnd = random.Random(3)
    for x in (-1.5, 1.5):
        beam((x, 0, -0.3), (x + rnd.uniform(-0.02, 0.02), rnd.uniform(-0.02, 0.02), 1.22), 0.13, 0.13, m["timber"], 0.02)
    for z in (0.48, 0.98):
        beam((-1.56, 0.0, z + rnd.uniform(-0.03, 0.03)), (1.56, 0.0, z + rnd.uniform(-0.03, 0.03)), 0.07, 0.12, m["planks"], 0.01)
    return "wooden rail fence segment, 3 m"


def bridge_wood(m):
    n, L, Wd, rise = 24, 12.0, 2.4, 0.7
    zf = lambda x: rise * (1 - (x / (L / 2)) ** 2)
    bm = bmesh.new(); top, bot = [], []
    for k in range(n + 1):
        x = -L / 2 + L * k / n; z = zf(x)
        top.append((bm.verts.new((x, -Wd / 2, z + 0.12)), bm.verts.new((x, Wd / 2, z + 0.12))))
        bot.append((bm.verts.new((x, -Wd / 2, z - 0.06)), bm.verts.new((x, Wd / 2, z - 0.06))))
    for k in range(n):
        a, b = top[k], top[k + 1]; c, d = bot[k], bot[k + 1]
        bm.faces.new((a[0], b[0], b[1], a[1])); bm.faces.new((c[1], d[1], d[0], c[0]))
        bm.faces.new((c[0], d[0], b[0], a[0])); bm.faces.new((a[1], b[1], d[1], c[1]))
    bm.faces.new((top[0][1], top[0][0], bot[0][0], bot[0][1])); bm.faces.new((top[-1][0], top[-1][1], bot[-1][1], bot[-1][0]))
    bmesh.ops.translate(bm, vec=(0, 0, -0.12), verts=bm.verts); bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    planks = material("deck", "weathered_planks", 1.2, rot90=True); make("deck", bm, planks)
    for y in (-0.8, 0.8):                                           # 보 (아래 받침)
        for k in range(4):
            x0, x1 = -L / 2 + L * k / 4, -L / 2 + L * (k + 1) / 4
            beam((x0, y, zf(x0) - 0.28), (x1, y, zf(x1) - 0.28), 0.2, 0.3, m["timber"])
    for y in (-Wd / 2 + 0.06, Wd / 2 - 0.06):                        # 난간
        xs = [-L / 2 + 0.3 + (L - 0.6) * k / 6 for k in range(7)]
        for x in xs:
            beam((x, y, zf(x) - 0.05), (x, y, zf(x) + 1.0), 0.11, 0.11, m["timber"])
        for x0, x1 in zip(xs[:-1], xs[1:]):
            beam((x0, y, zf(x0) + 1.0), (x1, y, zf(x1) + 1.0), 0.09, 0.12, m["timber"])
            beam((x0, y, zf(x0) + 0.5), (x1, y, zf(x1) + 0.5), 0.06, 0.09, m["timber"])
    for x in (-L / 2 + 0.2, L / 2 - 0.2):
        for y in (-0.8, 0.8):
            beam((x, y, -1.6), (x, y, 0.0), 0.22, 0.22, m["timber"])
    return "wooden footbridge 12 m span (along x), deck ends at y=0"


def bridge_stone(m):
    L, Wd = 14.0, 3.2; zt = lambda x: 1.5 * (1 - (x / (L / 2)) ** 2)
    ra, rh = 4.4, 2.6; pts = []
    for k in range(29):
        x = L / 2 - L * k / 28; pts.append((x, zt(x)))
    pts += [(-L / 2, -1.6), (-ra, -1.6)]
    for k in range(1, 20):
        a = math.pi - math.pi * k / 20; pts.append((ra * math.cos(a), -1.6 + rh * math.sin(a) + 0.0))
    pts += [(ra, -1.6), (L / 2, -1.6)]
    pts = pts[::-1]
    prism(pts, -Wd / 2, Wd / 2, m["found"])
    for y in (-Wd / 2 + 0.15, Wd / 2 - 0.15):
        for k in range(10):
            x0, x1 = -L / 2 + L * k / 10, -L / 2 + L * (k + 1) / 10
            beam((x0, y, zt(x0) + 0.3), (x1, y, zt(x1) + 0.3), 0.32, 0.62, m["found"], 0.02)
    return "stone arch bridge 14 m span (along x), deck ends at y=0"


def ruins(m):
    rnd = random.Random(11); W, D, T = 10.0, 7.0, 0.6

    def wall(x0, y0, x1, y1, h0, gaps):
        L = math.hypot(x1 - x0, y1 - y0); n = max(2, int(L / 0.4)); dx, dy = (x1 - x0) / L, (y1 - y0) / L; ph = rnd.uniform(0, 6.28)
        hs = [h0 * (0.3 + 0.7 * (0.5 + 0.5 * math.sin(k * 0.21 + ph)) ** 0.8 * (0.8 + 0.2 * math.sin(k * 0.67 + 2 * ph)))   # 부드럽게 무너진 윗면
              * (1 + 0.35 * max(0.0, 1 - min(k, n - 1 - k) / 3)) + rnd.uniform(-0.07, 0.07) for k in range(n)]   # 모서리는 더 남음
        for k in range(n):
            u0, u1 = L * k / n, L * (k + 1) / n; um = (u0 + u1) / 2
            if any(a <= um <= b for a, b, _ in gaps):
                hh = min((z for a, b, z in gaps if a <= um <= b), default=0)
                if hh <= 0.05:
                    continue
                h = hh
            else:
                h = max(0.3, hs[k])
            cx0, cy0, cx1, cy1 = x0 + dx * u0, y0 + dy * u0, x0 + dx * u1, y0 + dy * u1
            ex, ey = (T / 2 if abs(dy) > 0.5 else 0), (T / 2 if abs(dx) > 0.5 else 0)   # 벽 두께는 벽과 수직 방향
            box(min(cx0, cx1) - ex, min(cy0, cy1) - ey, -0.3, max(cx0, cx1) + ex, max(cy0, cy1) + ey, h, m["rubble"], 0.04)
    wall(-W / 2, -D / 2, W / 2, -D / 2, 3.6, [(4.2, 5.8, 0.0)])
    wall(-W / 2, D / 2, W / 2, D / 2, 4.6, [(3.0, 4.2, 1.2), (6.5, 7.6, 1.4)])
    wall(-W / 2, -D / 2, -W / 2, D / 2, 4.2, [(2.8, 4.0, 1.3)])
    wall(W / 2, -D / 2, W / 2, D / 2, 2.6, [(1.0, 2.2, 0.0)])
    for _ in range(26):
        x, y = rnd.uniform(-W / 2 - 1.5, W / 2 + 1.5), rnd.uniform(-D / 2 - 1.5, D / 2 + 1.5); sz = rnd.uniform(0.25, 0.6)
        bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1); bmesh.ops.scale(bm, vec=(sz * rnd.uniform(1, 1.8), sz, sz * 0.7), verts=bm.verts)
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.04, offset_type="OFFSET", segments=1, profile=0.5, affect="EDGES", clamp_overlap=True)
        bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Matrix.Rotation(rnd.uniform(0, 3.1), 3, "Z") @ Matrix.Rotation(rnd.uniform(-0.3, 0.3), 3, "X"), verts=bm.verts)
        bmesh.ops.translate(bm, vec=(x, y, sz * 0.25), verts=bm.verts); make("stone", bm, m["rubble"])
    box(-W / 2 + 0.4, -D / 2 + 0.4, -0.3, W / 2 - 0.4, D / 2 - 0.4, 0.04, m["cobble"], 0.02)
    return "ruined stone chapel walls with broken tops"


def cart(m):
    box(-1.0, -0.62, 0.62, 1.0, 0.62, 0.7, m["planks"], 0.01)
    for y in (-0.62, 0.62):
        box(-1.0, y - 0.03, 0.7, 1.0, y + 0.03, 1.02, m["planks"], 0.01)
    for x in (-1.0, 1.0):
        box(x - 0.03, -0.62, 0.7, x + 0.03, 0.62, 1.0, m["planks"], 0.01)
    for y in (-0.78, 0.78):
        tube(0.62, 0.55, 0.08, m["timber"], 24, rot=Matrix.Rotation(math.pi / 2, 3, "X"), move=(0, y + 0.04, 0.62))
        cyl(0.11, 0.2, m["timber"], 12, rot=Matrix.Rotation(math.pi / 2, 3, "X"), move=(0, y + 0.1, 0.62))
        for k in range(8):
            a = 2 * math.pi * k / 8
            beam((0, y, 0.62), (0.57 * math.cos(a), y, 0.62 + 0.57 * math.sin(a)), 0.05, 0.05, m["timber"], 0.006)
    cyl(0.04, 1.7, m["iron"], 8, rot=Matrix.Rotation(math.pi / 2, 3, "X"), move=(0, 0.85, 0.62))
    for y in (-0.45, 0.45):
        beam((0.9, y, 0.66), (2.7, y * 0.8, 0.12), 0.08, 0.08, m["timber"])
    beam((-0.95, 0, 0.62), (-1.0, 0, 0.0), 0.08, 0.08, m["timber"])
    return "two-wheel wooden hand cart"


def hay_bale(m):
    cyl(0.75, 1.2, m["hay"], 24, rot=Matrix.Rotation(math.pi / 2, 3, "X"), move=(0, 0.6, 0.72))
    return "round hay bale"


def ribbed(pts, rads, mat, ribs=12, seg=24):
    """골이 파인 관(선인장 줄기): 점 경로를 따라 고리, 끝은 둥글게 닫음."""
    bm = bmesh.new(); P = [Vector(p) for p in pts]; rings = []; u = None
    for i, p in enumerate(P):
        d = (P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]).normalized()
        if u is None:
            u = d.cross(Vector((1, 0, 0)) if abs(d.x) < 0.9 else Vector((0, 1, 0))).normalized()
        u = (u - d * u.dot(d)).normalized(); v = d.cross(u)         # 앞 고리 방향을 이어받아 비틀림 없음
        rings.append([bm.verts.new(p + (u * math.cos(t) + v * math.sin(t)) * rads[i] * (1 + 0.08 * math.cos(ribs * t)))
                      for t in (2 * math.pi * k / seg for k in range(seg))])
    for r0, r1 in zip(rings[:-1], rings[1:]):
        for k in range(seg):
            j = (k + 1) % seg; bm.faces.new((r0[k], r0[j], r1[j], r1[k]))
    tip = bm.verts.new(P[-1] + (P[-1] - P[-2]).normalized() * rads[-1] * 0.4)
    for k in range(seg):
        bm.faces.new((rings[-1][k], rings[-1][(k + 1) % seg], tip))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return make("cactus", bm, mat, mode="cyl")


def dome(p0, d, r, h):
    """p0 에서 d 방향으로 h 만큼 곧게, 끝은 반구처럼 줄어드는 점·반지름."""
    p0, d = Vector(p0), Vector(d).normalized(); pts, rads = [], []
    for k in range(7):
        pts.append(p0 + d * (h - r) * k / 6); rads.append(r)
    for a in (25, 50, 70, 84):
        pts.append(p0 + d * (h - r + r * math.sin(math.radians(a)))); rads.append(r * math.cos(math.radians(a)))
    return pts, rads


def cactus(m):
    """사구아로 선인장 3종(가지 2·1·0개). 변종마다 따로 합침."""
    green = material("cactus", None, color=(0.11, 0.2, 0.075), rough=0.55); out = {}
    for name, h, r, arms in (("cactus_a", 5.2, 0.3, [(2.2, 0.0, 1.6), (2.9, 3.3, 1.1)]), ("cactus_b", 3.6, 0.26, [(1.7, 1.2, 1.0)]), ("cactus_c", 2.1, 0.24, [])):
        start = len(PARTS); pts, rads = dome((0, 0, -0.3), (0, 0, 1), r, h + 0.3); ribbed(pts, rads, green)
        for z0, ang, up in arms:
            dx, dy = math.cos(ang), math.sin(ang); ra = r * 0.68; bend = 0.32; p, rr = [], []
            for k in range(4):                                     # 줄기 안에서 밖으로
                p.append((dx * (0.05 + 0.4 * k / 3), dy * (0.05 + 0.4 * k / 3), z0)); rr.append(ra)
            for k in range(1, 7):                                  # 위로 굽음
                a = math.pi / 2 * k / 6; ox = 0.45 + bend * math.sin(a)
                p.append((dx * ox, dy * ox, z0 + bend * (1 - math.cos(a)))); rr.append(ra)
            q, qr = dome(p[-1], (0, 0, 1), ra, up); ribbed(p + q[1:], rr + qr[1:], green)
        obs = PARTS[start:]; out[name] = obs
    return "saguaro cactus, 3 variants (5.2/3.6/2.1 m)", out


ASSETS = {"cactus": cactus, "cottage_stone": cottage_stone, "house_timber": house_timber, "house_plaster": house_plaster, "cabin_log": cabin_log,
          "barn": barn, "shed": shed, "market_stall": market_stall, "well": well, "fence": fence, "bridge_wood": bridge_wood,
          "bridge_stone": bridge_stone, "ruins": ruins, "cart": cart, "hay_bale": hay_bale}


def bounds(obs):
    vs = [o.matrix_world @ v.co for o in obs for v in o.data.vertices]
    lo = Vector((min(v.x for v in vs), min(v.y for v in vs), min(v.z for v in vs))); hi = Vector((max(v.x for v in vs), max(v.y for v in vs), max(v.z for v in vs)))
    return lo, hi


def preview(aid, obs):
    sc = bpy.context.scene; lo, hi = bounds(obs); c = (lo + hi) / 2; r = (hi - lo).length / 2
    camd = bpy.data.cameras.new("pv"); camd.lens = 35; cam = bpy.data.objects.new("pv", camd); sc.collection.objects.link(cam); sc.camera = cam
    cam.location = c + Vector((-0.75, -1.55, 0.6)).normalized() * r * 2.6
    cam.rotation_euler = (c - cam.location).to_track_quat("-Z", "Y").to_euler()
    gm = bpy.data.meshes.new("g"); bm = bmesh.new(); bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=r * 4); bm.to_mesh(gm); bm.free()
    g = bpy.data.objects.new("g", gm); sc.collection.objects.link(g)
    sc.render.engine = "BLENDER_WORKBENCH"; sc.display.shading.light = "STUDIO"; sc.display.shading.color_type = "TEXTURE"
    sc.display.shading.show_cavity = True; sc.display.shading.show_shadows = True; sc.display.render_aa = "8"
    sc.render.resolution_x, sc.render.resolution_y = 640, 440; sc.render.image_settings.file_format = "JPEG"
    sc.render.filepath = os.path.join(OUT, f"preview_{aid}.jpg"); bpy.ops.render.render(write_still=True)


info = json.load(open(os.path.join(OUT, "buildings.json"))) if os.path.exists(os.path.join(OUT, "buildings.json")) else {}
for aid, fn in ASSETS.items():
    if ONLY and aid not in ONLY:
        continue
    bpy.ops.wm.read_factory_settings(use_empty=True); PARTS.clear(); random.seed(hash(aid) & 0xffff)
    note = fn(M()); groups = {aid: list(PARTS)}
    if isinstance(note, tuple):                                   # 변종이 있는 자산: 묶음마다 따로 합침(노드 이름 = 변종 이름)
        note, groups = note
    lo, hi = bounds(list(PARTS)); joined = []
    for gname, obs in groups.items():
        with bpy.context.temp_override(active_object=obs[0], selected_objects=obs, selected_editable_objects=obs):
            bpy.ops.object.join()
        obs[0].name = gname; joined.append(obs[0])
    ob = joined[0]
    for o in bpy.context.scene.objects:
        o.select_set(o in joined)
    bpy.context.view_layer.objects.active = ob
    path = os.path.join(OUT, aid + ".glb")
    kw = dict(filepath=path, export_format="GLB", use_selection=True, export_apply=True, export_image_format="JPEG")
    try:
        bpy.ops.export_scene.gltf(**kw, export_image_quality=86)
    except TypeError:
        bpy.ops.export_scene.gltf(**kw)
    tris = sum(len(p.vertices) - 2 for o in joined for p in o.data.polygons)
    texs = sorted({n.image.filepath.split(os.sep)[-2] for o in joined for mm in o.data.materials for n in mm.node_tree.nodes if n.type == "TEX_IMAGE" and n.image})
    info[aid] = {"size": [round(hi.x - lo.x, 2), round(hi.z - lo.z, 2), round(hi.y - lo.y, 2)], "min_y": round(lo.z, 2), "tris": tris,
                 "bytes": os.path.getsize(path), "front": "+z", "textures": texs, "note": note}
    print("built", aid, info[aid], flush=True)
    preview(aid, joined)
json.dump(info, open(os.path.join(OUT, "buildings.json"), "w"), indent=1)
print("make_buildings ok", flush=True)
