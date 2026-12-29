# Poly Haven(CC0) 자산 묶음을 한 번 받아 캐시에 둔다. scene.py 는 이 캐시만 읽는다(실행 중 인터넷 안 씀).
# 쓰기: python fetch_assets.py <캐시폴더>      (Blender 의 python 도 됨)
import json, os, ssl, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

UA = {"User-Agent": "DominionScene/1.0 (github.com/jake12733/dominion-object)"}
# 역할 -> (Poly Haven id, 한 장이 덮는 크기 m)
TEX = {"grass": ("leafy_grass", 3), "forest": ("forrest_ground_01", 3), "rock": ("aerial_rocks_02", 9),
       "sand": ("aerial_beach_01", 6), "snow": ("snow_02", 4), "cliff": ("cliff_side", 8),
       # v3: 사막·협곡·강 골짜기·들판·마을
       "desert": ("sandstone_cracks", 6), "drygravel": ("dry_ground_rocks", 4), "strata": ("dry_riverbed_rock", 10),
       "redground": ("red_laterite_soil_stones", 5), "redsand": ("red_sand", 5), "meadow": ("rocky_terrain_02", 16),
       "riverbed": ("river_small_rocks", 3), "furrows": ("farm_furrows", 5),
       "path": ("stony_dirt_path", 4), "cobble": ("cobblestone_floor_04", 3)}
HDRI = {"day": "kloofendal_48d_partly_cloudy_puresky", "sunset": "belfast_sunset_puresky",
        "overcast": "overcast_soil_puresky", "clear": "kloofendal_43d_clear_puresky",
        "night": "qwantani_night_puresky", "studio": "photo_studio_01"}
MODELS = {"tree": "tree_small_02", "pine": "fir_tree_01", "grass": "grass_medium_01", "fern": "fern_02",
          "rocks": "rock_moss_set_01", "boulder": "boulder_01", "fort": "modular_fort_01", "ship": "ship_pinnace",
          "firepit": "stone_fire_pit", "table": "outdoor_table_chair_set_01", "log": "dead_tree_trunk_02", "lantern": "Lantern_01",
          "shrub_a": "shrub_03", "shrub_b": "shrub_04", "cliff_a": "rock_face_01", "cliff_b": "rock_face_02",
          "stump": "tree_stump_01", "barrels": "wooden_barrels_01", "crate": "wooden_crate_01",
          # v3: 나무·꽃·덤불·사막 바위·마을 소품 (모두 Poly Haven CC0)
          "broadleaf": "island_tree_02", "jacaranda": "jacaranda_tree", "quiver": "quiver_tree_01", "palm": "quiver_tree_02",
          "flowers_a": "flower_gazania", "flowers_b": "flower_ursinia", "flowers_c": "flower_heliophila", "dandelion": "dandelion_01",
          "bush_dry": "wild_rooibos_bush", "bush_green": "shrub_01", "nettle": "nettle_plant", "succulent_a": "crystalline_iceplant",
          "succulent_b": "cheiridopsis_succulent", "drybranch": "dry_branches_medium_01", "dboulder_a": "namaqualand_boulder_02",
          "dboulder_b": "namaqualand_boulder_04", "dstones": "namaqualand_rocks_01", "dcliff_a": "namaqualand_cliff_01", "dcliff_b": "namaqualand_cliff_02",
          "streetlamp": "street_lamp_01", "bench": "painted_wooden_bench", "picnic": "wooden_picnic_table", "pier": "modular_wooden_pier",
          "ship_b": "dutch_ship_medium", "statue": "gothic_statue", "wine_barrel": "wine_barrel_01", "bucket": "wooden_bucket_01",
          "basket": "wicker_basket_01", "lantern_b": "wooden_lantern_01", "planter": "planter_box_01", "chest": "treasure_chest", "crate_b": "wooden_crate_02"}


def _ctx():
    try:
        from pip._vendor import certifi  # 윈도 Blender 파이썬은 인증서 묶음이 없을 때가 있음
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


CTX = _ctx()


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), context=CTX, timeout=180) as r:
        return r.read()


def save(job):
    url, dst = job
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    data = get(url)
    with open(dst + ".part", "wb") as f:
        f.write(data)
    os.replace(dst + ".part", dst)


def main(root):
    jobs, man = [], {"source": "https://polyhaven.com (CC0)", "textures": {}, "hdris": {}, "models": {}}
    for role, (aid, tile) in TEX.items():
        f = json.loads(get(f"https://api.polyhaven.com/files/{aid}"))
        keys = {k.lower(): k for k in f}
        maps = {}
        for key, out in (("diffuse", "diff"), ("nor_gl", "nor"), ("rough", "rough")):
            dst = f"textures/{aid}/{out}_2k.jpg"
            jobs.append((f[keys[key]]["2k"]["jpg"]["url"], dst)); maps[out] = dst
        man["textures"][role] = {"id": aid, "tile": tile, **maps}
    for role, aid in HDRI.items():
        f = json.loads(get(f"https://api.polyhaven.com/files/{aid}"))
        for res in ("1k", "2k"):
            jobs.append((f["hdri"][res]["hdr"]["url"], f"hdris/{aid}_{res}.hdr"))
        man["hdris"][role] = {"id": aid, "render": f"hdris/{aid}_2k.hdr", "web": f"hdris/{aid}_1k.hdr"}
    for role, aid in MODELS.items():
        g = json.loads(get(f"https://api.polyhaven.com/files/{aid}"))["gltf"]["1k"]["gltf"]
        base = f"models/{aid}/"
        jobs.append((g["url"], base + os.path.basename(g["url"])))
        jobs += [(v["url"], base + rel) for rel, v in g.get("include", {}).items()]
        man["models"][role] = {"id": aid, "file": base + os.path.basename(g["url"])}
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(save, [(u, os.path.join(root, d)) for u, d in jobs]))
    json.dump(man, open(os.path.join(root, "assets.json"), "w"), indent=1)
    print("ok", len(jobs), "files")


if __name__ == "__main__":
    main(sys.argv[1])
