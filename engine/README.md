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

- 명령줄: `python compose.py spec.json out_dir [--seed 3]`, 시험: `python compose.py --selftest [폴더]` (coast, camping, snowcastle).
- spec 은 Qwen 출력 그대로 넣어도 됨: `clean()` 이 앞뒤 공백·대소문자를 정리하고, 모르는 type/ground/sky 는 기본값, 목록에 없는 asset 중 땅 이름(oasis, pond, lake...)은 버리고 나머지는 make 로 바꾼다.
- 자산 목록은 `library.json` (경로는 앱 기준 `assets/...`, 모두 CC0 Poly Haven).

## 2. 워커 순서

1. 글 -> Qwen3-4B (`spec_prompt.md` 의 `## 시스템 지시문` 아래 + `입력: <글>\n출력:`) -> spec JSON
2. `compose(spec, out_dir, seed)`
3. `make` 항목마다 `prompt` 로 그림 -> TRELLIS -> gltfpack(meshopt+양자화) -> `out_dir/objects/<id>.glb`
4. out_dir 파일 전부를 앱에 보냄. 없는 `objects/<id>.glb` 는 앱이 조용히 건너뜀.

## 3. scene.json (version 1)

`title, seed, size, terrain{height,n,min,max,splat,layers[4],skirt}, water{level,color,normal}|null, sky{hdri...}, sun{azimuth,elevation,color}, time, fog{amount,density,falloff,base,color}, camera{position,target,fov_h}, models{자산id: {kind,file,variants}}, instances[{asset,kind,items:[[x,y,z,회전도,배율,변종]]}], objects[{id,src,position,rotation_y,size,asset?,scale?}]`

- 높이: little-endian uint16, n x n, `min + v/65535*(max-min)` m. 섞임 지도 RGB = 바위, 모래, 눈 (나머지 = 바탕).
- 경로는 꾸러미 안(`objects/...`, `terrain/...`) 먼저, 없으면 앱 기준(`assets/...`).

## 4. 앱에 붙이기

직접: `import { mountEngine } from './engine/engine.js'`
`const eng = await mountEngine(el, { files: Map(상대경로 -> Blob) | base: '꾸러미 주소/', quality: 'auto'|'high'|'low' })`
-> `addObject(Blob|주소, {name,size})`, `renderPhoto({samples})` -> Blob(JPEG), `exportGLB()` -> Blob, `setTime(시)`, `setFog(0~1)`, `dispose()`. 폰(굵은 포인터)은 자동 low: DPR 1, GTAO 끔, 작은 그림자, 풀 줄임.

iframe: `scene.html?embed=1` (같은 출처 `location.origin` 메시지만 받음)

| 방향 | 메시지 |
|-|-|
| 앱 -> 장면 | `{type:'dobj-scene', files: Map}`, `{type:'dobj-add-object', glb: Blob, name}`, `{type:'dobj-photo-request', samples}`, `{type:'dobj-export-request'}` |
| 장면 -> 앱 | `{type:'dobj-scene-ready', stage:'page'}` (메시지 받을 준비), `{type:'dobj-scene-ready', stage:'scene', stats}` (장면 뜸), `{type:'dobj-photo', blob, stats}`, `{type:'dobj-glb', blob}`, `{type:'dobj-scene-error', message}` |

보기 화면: `scene.html?s=scenes/coast/` (꾸러미), `scene.html?o=물체.glb` (스튜디오에서 물체 하나).

## 5. 자산 다시 만들기 (한 번만, 실행에는 필요 없음)

`tools/prep_models.mjs` (gltf-transform, MIT), `tools/prep_textures.py`, `tools/blender_prep.py` (나무 빌보드·성/등대 정리에만 Blender 사용).
