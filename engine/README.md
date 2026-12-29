# 도미니온 엔진 (배경 + 물체, 한 렌더러)

실행할 때 Blender·Unreal 없음. 서버는 `compose.py`(순수 파이썬)로 장면 꾸러미를 만들고, 앱은 `docs/engine/*.js`(three@0.170.0)로 보여 주고 고치고 사진을 뽑는다.

## 1. compose() (워커)

```python
from compose import compose            # numpy, PIL, scipy 만 씀
r = compose(spec, out_dir, seed=None)  # 장면 하나 0.2~0.7초
# r = {"files": ["scene.json", "terrain/height.u16", "terrain/splat.png"],
#      "make": [{"id": "4-pair-of-brown-hiking-boots", "prompt": "pair of brown hiking boots",
#                "size": [w, h, d], "position": [x, y, z], "rotation_y": 40.0}]}
```

- 명령줄: `python compose.py spec.json out_dir [--seed 3]`, 시험: `python compose.py --selftest [폴더]` (coast, camping, snowcastle, desert, valley, village, beach, mesa, farmland: 각 0.2~0.5초).
- 지형 종류(v3): coast, lake, mountain, island, flat, hills + desert(모래언덕), valley(굽이치는 강·둔치·비탈), beach(모래사장·야자수), mesa(계단 고원·마른 협곡), farmland(밭·농가·건초더미 자동), village(길·광장·집·울타리·가로등·우물 자동). `at: "river"` 다리는 강을 가로질러 강폭에 맞춰 커지고, pier 는 물 쪽으로 놓인다.
- spec 은 Qwen 출력 그대로 넣어도 됨: `clean()` 이 앞뒤 공백·대소문자를 정리하고, 모르는 type/ground/sky 는 기본값, 목록에 없는 asset 중 땅 이름(oasis, pond, lake...)은 버리고 나머지는 make 로 바꾼다.
- 자산 목록은 `library.json` (경로는 앱 기준 `assets/...`, 모두 CC0 Poly Haven).

## 2. 워커 순서

1. 글 -> Qwen3-4B (`spec_prompt.md` 의 `## 시스템 지시문` 아래 + `입력: <글>\n출력:`) -> spec JSON
2. `compose(spec, out_dir, seed)`
3. `make` 항목마다 `prompt` 로 그림 -> TRELLIS -> gltfpack(meshopt+양자화) -> `out_dir/objects/<id>.glb`
4. out_dir 파일 전부를 앱에 보냄. 없는 `objects/<id>.glb` 는 앱이 조용히 건너뜀.

## 3. scene.json (version 1)

`title, seed, size, terrain{height,n,min,max,splat,layers[4],skirt}, water{level,color,normal}|null, sky{hdri...}, sun{azimuth,elevation,color}, time, fog{amount,density,falloff,base,color}, camera{position,target,fov_h}, models{자산id: {kind,file,variants}}, instances[{asset,kind,items:[[x,y,z,회전도,배율,변종]]}], objects[{id,src,position,rotation_y,size,asset?,scale?}]`

- 높이: little-endian uint16, n x n, `min + v/65535*(max-min)` m. 섞임 지도 RGB = layers[1], layers[2], layers[3] 의 무게(나머지 = layers[0] 바탕). 예전 지형은 바위·모래·눈, 새 지형은 종류마다 다름(예: 마을 = 바위·흙길·자갈광장).
- 높이·섞임 지도 모두 1행 = z -size/2, 1열 = x -size/2. (v3 에서 엔진이 섞임 지도를 z 로 뒤집어 읽던 것을 고침. 예전 꾸러미도 제자리에 보임.)
- instances 의 kind: tree, grass, fern, shrub, rock, cliffrock, prop, building, ship, plant(바람에 안 흔들리는 선인장 등).
- 경로는 꾸러미 안(`objects/...`, `terrain/...`) 먼저, 없으면 앱 기준(`assets/...`).

## 4. 앱에 붙이기

직접: `import { mountEngine } from './engine/engine.js'`
`const eng = await mountEngine(el, { files: Map(상대경로 -> Blob) | base: '꾸러미 주소/', quality: 'auto'|'high'|'low' })`
-> `addObject(Blob|주소, {name,size})`, `renderPhoto({samples})` -> Blob(JPEG), `exportGLB()` -> Blob, `setTime(시)`, `setFog(0~1)`, `dispose()`. 폰(굵은 포인터)은 자동 low: DPR 1, GTAO 끔, 작은 그림자, 풀 줄임.
- 폰(low)은 `assets/lite.json` 대응표로 `assets/lite/...` 가벼운 판을 받음(모델 그림 512·잎 1/4, 땅 그림 1K, HDRI 1K). 끄려면 `{ lite: false }`. 대응표에 없는 파일은 원래 것. 장면 하나 폰 첫 내려받기 7~20MB.
- 사진: 경로추적 결과에 실시간과 같은 높이 안개를 섞음(안개 양은 래스터 한 번). 화면 밖 풀·작은 소품은 빼고, 그림이 48장을 넘으면 한 장 512 로 올림(8GB GPU).

iframe: `scene.html?embed=1` (같은 출처 `location.origin` 메시지만 받음)

| 방향 | 메시지 |
|-|-|
| 앱 -> 장면 | `{type:'dobj-scene', files: Map}`, `{type:'dobj-add-object', glb: Blob, name}`, `{type:'dobj-photo-request', samples}`, `{type:'dobj-export-request'}` |
| 장면 -> 앱 | `{type:'dobj-scene-ready', stage:'page'}` (메시지 받을 준비), `{type:'dobj-scene-ready', stage:'scene', stats}` (장면 뜸), `{type:'dobj-photo', blob, stats}`, `{type:'dobj-glb', blob}`, `{type:'dobj-scene-error', message}` |

보기 화면: `scene.html?s=scenes/coast/` (꾸러미), `scene.html?o=물체.glb` (스튜디오에서 물체 하나).

## 5. 자산 다시 만들기 (한 번만, 실행에는 필요 없음)

`tools/prep_models.mjs` (gltf-transform, MIT; 폰용 lite 판도 만듦), `tools/prep_textures.py` (웹 2K + 폰 1K, lite.json, library.json), `tools/blender_prep.py`·`blender_prep2.py` (나무 빌보드·성/등대 정리), `tools/make_buildings.py` (집·다리·울타리 등 건물 모양, 선인장). Blender 는 준비에만 쓰고 실행에는 필요 없음.
