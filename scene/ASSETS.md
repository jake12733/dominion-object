# 장면 자산 목록 (v3, 모두 CC0 1.0)

라이선스: CC0 1.0 (공개 도메인, 상업 사용·수정·재배포 가능, 출처 표기 의무 없음). Poly Haven: https://polyhaven.com/license
- 파일마다 `engine/library.json` 의 `license`·`source`·`license_note` 에 같은 내용이 있다. 만화풍(Kenney 등)은 넣지 않았다.
- 받기: `fetch_assets.py <캐시>` 가 한 번 받아 둔다(이 PC: `D:\Dominion-tools\polyhaven`). 엔진용 손질: `engine/tools/prep_textures.py`, `prep_models.mjs`, `blender_prep2.py`(나무 빌보드), `make_buildings.py`(건물).
- 폰용 가벼운 판: `docs/assets/lite/` (모델 그림 512·잎 줄임, 땅 그림 1K, HDRI 1K). `docs/assets/lite.json` 이 원래 경로 -> 가벼운 경로 대응표. 엔진이 낮은 품질(폰)일 때만 쓴다.

## 땅 텍스처 (diff / nor_gl / rough, 웹 2K, 폰 1K)
| 역할 | Poly Haven ID | 쓰는 지형 |
|-|-|-|
| grass | leafy_grass | 해안·호수·언덕 바탕 |
| meadow | rocky_terrain_02 | 마을·농지·골짜기·해변 바탕(초록 들풀) |
| forest | forrest_ground_01 | 숲 바닥, 골짜기 비탈 |
| rock | aerial_rocks_02 | 바위 비탈 |
| cliff | cliff_side | 절벽 |
| sand | aerial_beach_01 | 모래사장 |
| snow | snow_02 | 눈 |
| desert | sandstone_cracks | 사막 모래언덕 바탕 |
| drygravel | dry_ground_rocks | 사막 언덕 사이 낮은 곳, 협곡 |
| strata | dry_riverbed_rock | 사막·협곡 벼랑 |
| redground | red_laterite_soil_stones | 메사 고원 |
| redsand | red_sand | 협곡 바닥, 사막 얼룩 |
| riverbed | river_small_rocks | 강가 자갈 |
| furrows | farm_furrows | 밭 고랑 |
| path | stony_dirt_path | 마을·농지 흙길 |
| cobble | cobblestone_floor_04 | 마을 광장 |

## 하늘 HDRI (웹 1K, 사진 2K)
day kloofendal_48d_partly_cloudy_puresky, sunset belfast_sunset_puresky, overcast overcast_soil_puresky, clear kloofendal_43d_clear_puresky, night qwantani_night_puresky, studio photo_studio_01 (모두 https://polyhaven.com/a/<ID>)

## 나무 (흩뿌리기, 멀리는 빌보드)
| 역할 | Poly Haven ID | 비고 |
|-|-|-|
| tree | tree_small_02 | 활엽수 |
| pine | fir_tree_01 | 침엽수 3종 |
| broadleaf | island_tree_02 | 넓은잎 나무 |
| jacaranda | jacaranda_tree | 보라꽃 큰 나무 |
| deadtree | jacaranda_tree | 잎을 뺀 마른 나무(같은 파일에서 만듦) |
| quiver | quiver_tree_01 | 사막 알로에나무 |
| palm | quiver_tree_02 | 야자수 자리(진짜 야자수 CC0 실사 모델이 Poly Haven 에 없음) |
| cactus | (직접 만듦) | 기둥 선인장 3종, `make_buildings.py`, CC0 |

## 풀·꽃·덤불·바위
grass grass_medium_01, fern fern_02, shrub_a shrub_03, shrub_b shrub_04, flowers_a flower_gazania, flowers_b flower_ursinia, flowers_c flower_heliophila, dandelion dandelion_01, bush_dry wild_rooibos_bush, nettle nettle_plant, succulent_a crystalline_iceplant, succulent_b cheiridopsis_succulent, drybranch dry_branches_medium_01, rocks rock_moss_set_01, boulder boulder_01, cliff_a rock_face_01, cliff_b rock_face_02, dboulder_a namaqualand_boulder_02, dboulder_b namaqualand_boulder_04, dstones namaqualand_rocks_01, dcliff_a namaqualand_cliff_01, dcliff_b namaqualand_cliff_02

## 소품·배 (Poly Haven)
firepit stone_fire_pit, table outdoor_table_chair_set_01, log dead_tree_trunk_02, stump tree_stump_01, lantern Lantern_01, lantern_b wooden_lantern_01, barrels wooden_barrels_01, wine_barrel wine_barrel_01, crate wooden_crate_01, crate_b wooden_crate_02, chest treasure_chest, bucket wooden_bucket_01, basket wicker_basket_01, planter planter_box_01, streetlamp street_lamp_01, bench painted_wooden_bench, picnic wooden_picnic_table, pier modular_wooden_pier, statue gothic_statue, ship ship_pinnace, ship_b dutch_ship_medium, castle·lighthouse modular_fort_01 부품 조립

## 건물·구조물 (모양 직접 만듦 + Poly Haven 그림)
Poly Haven 에는 완성된 집 모델이 없어 `engine/tools/make_buildings.py`(Blender, 준비 때만)로 모양을 만들었다. 모양은 CC0 로 공개, 그림은 Poly Haven CC0 1K.
- cottage_stone(돌집), house_timber(목조 2층집), house_plaster(회벽집), cabin_log(통나무 오두막), barn(헛간), shed(창고), market_stall(시장 노점), well(우물), fence(울타리), bridge_wood·bridge_stone(다리), ruins(폐허), cart(수레), hay_bale(건초더미)
- 쓴 그림: castle_brick_07, clay_roof_tiles_02, cobblestone_floor_04, dark_wood, distressed_painted_planks, medieval_wood, plastered_wall_03, reed_roof_04, roof_planks, roof_slates_02, rough_linen, rustic_stone_wall, stone_wall_04, weathered_plank_siding, weathered_planks, white_plaster_rough_01, wood_trunk_wall, wooden_gate

## 크기 (2026-12-29)
- `docs/assets` 합계 약 225MB(한도 250MB), 가장 큰 파일 pine.glb 20.1MB(한도 25MB). 그중 폰용 `lite/` 약 51MB.
- 폰 첫 내려받기(장면 하나): 7~20MB.

## 없는 것 (남은 한계)
- 자작나무·실사 야자수: Poly Haven 에 CC0 실사 모델이 없어 넣지 않음(야자수 자리는 quiver_tree_02).
- 건물은 단순한 상자 모양(창·문·지붕은 있음). 교회·탑 같은 특별한 건물은 make(물체 엔진)로 만든다.