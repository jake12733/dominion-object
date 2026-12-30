# Dominion Object

글이나 사진을 넣으면 텍스처가 입혀진 3D 모델(GLB)을 만들고, 글로 배경(지형·하늘·물·숲·건물)까지 만들어 한 화면에서 보고 고치고 사진처럼 렌더하는 앱입니다. PC와 폰에 설치해서 씁니다. 실행할 때 Blender·Unreal 은 쓰지 않습니다(도미니온 엔진).

- 앱 주소: https://jake12733.github.io/dominion-object/
- PC(크롬·엣지): 주소를 열고 주소창 오른쪽 설치 아이콘 또는 앱 안의 [앱 설치]
- 안드로이드: [APK 받기](https://github.com/jake12733/dominion-object/releases/latest/download/dominion-object.apk) 후 설치, 또는 크롬으로 열고 [앱 설치]
- 아이폰: 사파리로 열고 공유 → 홈 화면에 추가 (AR 은 USDZ 로 바로 봄)

## 흐름

1. 글 입력 → 한국어면 먼저 짧게 직역(같은 소리 다른 뜻 낱말을 물건 뜻으로: 시험 20개 중 맞게 읽음 10 → 16) → AI 가 3D 에 맞는 그림 설명으로 다듬음(Qwen3-4B) → 그림 4장(Z-Image-Turbo)
2. 마음에 드는 그림 고르기 (또는 내 사진 올리기. 같은 물건을 앞·뒤·옆에서 찍은 사진을 최대 4장 한꺼번에 고르면 안 보이는 쪽도 본 대로 만듦)
3. 3D 변환: 사진 1장은 Pixal3D(배경 지우기 → 화각 재기 → 형태 → 세밀화 → 색 → 면 정리 → UV → 텍스처·노멀 굽기), 2~4장은 TRELLIS.2(뼈대를 4개 만들어 사진 윤곽과 가장 맞는 것을 고르고, 걸음마다 사진을 한 장씩 번갈아 봄. 색은 앞 두 걸음만 모든 사진을 평균). 둘 다 사진에 보이는 면은 사진 색을 그대로 입힘(여러 장은 사진마다 찍은 방향과 카메라를 찾고, 남은 어긋남만큼 사진을 부드럽게 휘어서). 마지막에 바닥에 세우고 앞면을 맞춤
4. 앱에서 돌려 보기, AR, 높이(m) 맞춰 GLB·FBX·USDZ·OBJ·STL 내려받기, 보관함 저장
5. 면 수 고르기: 기본(빠르게 15만·고품질 30만) / 1만(모바일 게임) / 5만 / 30만 / 100만. 줄여도 자잘한 요철은 노멀맵에 남음
6. 보관함 [백업 파일로 저장]·[백업 불러오기]: 계정 없이 파일 하나(.dobj)로 모델·배경을 다른 기기에 옮김

배경([배경] 탭):

1. 글 → Qwen3-4B 가 장면 설계(JSON: 지형 종류, 바닥, 하늘, 안개, 숲 밀도, 물체 목록). 지형은 해안·호수·섬·산·평지·눈산에 더해 사막 모래언덕·강 골짜기·해변·메사(협곡)·농지·마을
2. `engine/compose.py`(numpy·PIL·scipy, 0.2~0.7초)가 지형 높이·섞임 지도·나무/풀/바위 배치를 만듦. 마을은 길·광장·집·울타리·가로등·우물, 농지는 농가·밭·건초, 강에는 강폭에 맞춘 다리를 저절로 놓고, 물에 걸친 물체는 가까운 마른 땅으로 옮김
3. 자산 목록에 없는 물체는 위 3D 엔진으로 바로 만들어 넣음 (빠르게 1개, 정교하게 4개)
4. 앱의 `docs/engine`(three.js)이 PBR 재질, HDRI 하늘빛, 그림자, AO, 블룸, 톤 매핑, 안개, 물, GPU 인스턴싱 숲으로 보여 주고, 이동·회전·크기·복제·삭제, 시간·안개 조절, 경로 추적 사진 렌더(three-gpu-pathtracer), GLB 내보내기를 함. [지금 물체 넣기]로 만든 물체를 장면에 바로 넣음

## 속도 (실측, 2026-12-30 저녁, H100 서버리스, 서버가 켜져 있을 때, 받기 포함)

| 일 | 도미니온 | 참고: Tripo H3.5 |
|---|---|---|
| 그림 4장 (설명 다듬기 포함) | 20~26초 (12-29 값) | |
| 3D 빠르게, 사진 1장 (2K 텍스처, meshopt 로 3MB 안팎) | 가운데값 17.6초 (16.8~18.1초, 5번) | 약 115초 |
| 3D 빠르게, 사진 3장 (앞·뒤·옆) | 가운데값 28.8초 (19.6~34.0초, 11번) | 약 115초(다중 사진) |
| 3D 장난감용 pro 6만 5천 면, 사진 1장 / 3장 | 17.7초 / 27.8초 (1번씩) | |
| 3D 고품질 (30만 면, 4K 텍스처, 6MB 안팎), 사진 1장 / 3장 | 27.8초 / 37.8초 (가운데값, 3번씩) | 약 115초 |
| 3D 면 1만 (모바일 게임용, 빠르게) | 31초, 2.0MB (12-29 값) | |
| 배경 (새 물체 없음 / 새 물체 1개) | 17~21초 (2번) / 49초 (1번) | 없음 |
| 서버가 쉬고 있을 때 첫 3D | 30~50초 더 걸림 | |

흔들림: 위 값은 기계가 한가할 때. 같은 날 저녁 한 번은 4~5분 동안 한 번에 35~60초로 늘었음(30번 가운데 6번): 같은 기계를 쓰는 다른 손님 때문에 CPU 일(사진 자르기·굽기·입히기)만 몇 배 느려지는 것으로 보임(추정). 결과 정보의 `load` 가 `cpus` 에 가까우면 그 경우. H100 이 없어 A40 이 배정되면 빠르게 3장 36~77초, 고품질 3장 62~119초. 텍스처 굽기·파일 저장이 2초에서 14초까지 늘던 것은 스레드를 16개로 제한해 없앰(운영 H100 은 CPU 몫이 안 보여(max) torch 가 100개 넘게 띄웠음).

첫 요청을 빠르게: 앱이 글을 쓰기 시작하거나 사진을 고르는 순간 서버를 깨우며 곧 쓸 일(그림 / 사진 1장 / 여러 장)을 알리면, 서버가 막대 하나를 실제로 만들어 모델을 미리 올려 둠. 진짜 요청이 오면 바로 비켜 줌.

색: 사진에 보이는 면은 사진 색을 그대로 입힘. 여러 장은 사진마다 어디서 찍었는지 먼저 찾는데, 정답 스캔 22개(사진 66장)에서 방향 오차가 앞 사진 평균 3.0도 · 다른 사진 5.7도, 앞뒤를 뒤집은 것 0장, 일부러 섞은 다른 물건 사진 44장은 모두 걸러짐. 맞지 않는 사진(자세가 다르거나 다른 물건)은 입히지 않음. 사진에 안 보이는 면은 만들어진 색을 사진에 맞춰 고침.

모양 검사 (2026-12-30): 정답 3D 스캔이 있는 물건 22개(Google Scanned Objects, CC BY 4.0)를 사진 3장씩으로 만들어 견준 모양 오차 평균은 물건 크기의 0.96%(뼈대 고르기·사진 번갈아 보기 전 1.20%), 색 오차는 앞 14.6 · 뒤옆 15.5(사진 색 입히기 전 19.9 · 21.4). 고품질을 1536 으로 만들어도 모양 오차가 같아서(6개, 1.07%) 1024 로 만들고 텍스처만 4K 로 키움. 여러 장에 Pixal3D 여러 장용을 쓰면 평균 1.25%이고 실제 사진 4묶음 중 3묶음에서 물건이 휘거나 겹쳐서 쓰지 않음(사진마다 찍은 위치를 알아야 하는데 사진만으로 찾은 위치가 조금만 틀려도 그렇게 됨).

빨라진 이유: 3D 모델을 int8 로(사진 1장은 Pixal3D), 걸음 수(12·12·5·6)와 요철용 모양 해상도(512) 줄이기, 여러 장은 걸음마다 사진 한 장씩만 계산, 사진 입히기의 무거운 부분을 C 로(`native/paint.c`), 결과 조각을 한꺼번에 올리고 받기, torch 2.11+cu130 (드라이버 580 이상일 때 볼륨의 `cu130.tar.zst` 로 바꿔 끼움, 아니면 원래 cu128), 미리보기·UV 그림 노드 빼기, numba UV 묶기(16스레드), H100 에서 모델 GPU 상주(`--highvram`), GLB 를 gltfpack(meshopt) 로 1/3 크기로 보내기.

비용 (H100 서버리스 시간당 5.89달러 기준): 3D 1개 계산 시간 값은 빠르게 약 0.02(1장)~0.04달러(3장), 고품질 약 0.04~0.06달러. 한 개만 만들고 쉬면 켜지기·대기 2분까지 쳐서 약 0.3달러. Tripo Pro 는 1개 약 0.46달러.

## 구조

- `docs/`: 앱(PWA). GitHub Pages 로 배포. 서버 키는 기기 안(localStorage)에만 저장
  - `docs/scene.html`, `docs/engine/*.js`: 도미니온 엔진(장면 보기·편집·사진 렌더). 앱 안에서는 `scene.html?embed=1` 로 끼워 씀. 규약은 `engine/README.md`
  - `docs/assets/`: CC0 자산 225MB(Poly Haven 모델·땅 재질 16종·HDRI 6종, 직접 만든 집 4종·헛간·창고·노점·우물·울타리·다리·폐허·수레·건초·선인장도 CC0). `assets/lite/` 는 폰용 가벼운 판(모델 그림 512, 땅 1K, HDRI 1K): 폰 첫 내려받기 7~20MB(마을 실측 15MB), 예전 28~32MB
  - `docs/scenes/`: 예시 장면 9개(coast·camping·snowcastle·desert·valley·village·beach·mesa·farmland, 예: `scene.html?s=scenes/village/`). 사진 렌더는 실시간과 같은 높이 안개, 풀 45m·덤불 90m까지(RTX 4060 64표본 14~36초)
- `engine/`: 서버의 장면 설계 엔진 `compose.py`, 자산 목록 `library.json`, LLM 지시문 `spec_prompt.md`, 자산 다시 만들기 도구(실행에는 필요 없음)
- 안드로이드 APK: PWABuilder(Bubblewrap, TWA)로 만든 것. 앱 연결 파일은 jake12733.github.io/.well-known/assetlinks.json
- `worker/`: RunPod 서버리스 워커. 이미지 `runpod/worker-comfyui:5.10.0-base` + 네트워크 볼륨 `dobj-fast`(CA-MTL-1 고성능, `/runpod-volume`)
  - `start.sh`: 새 ComfyUI(0.50) 코드·패키지 풀기, 볼륨(NFS 초당 2~4GB)의 모델을 복사 없이 바로 읽되 켜지는 동안 8갈래로 미리 읽기, ComfyUI·핸들러 실행
  - 3D 모델은 int8(ConvRot) 두 개: 사진 1장용 Pixal3D(5.6GB)와 여러 장용 TRELLIS.2(5.3GB). bf16 과 모양 오차가 같고 용량은 절반. 나머지 모델은 bf16. 볼륨 40GB 에 다 들어감
  - `custom_nodes/dobj_fix.py`: cu130 에서 Qwen 글 생성이 cuDNN 오류로 멈추는 것 피하기(SDPA 에서 cuDNN 빼기), 사진 화각 재기(`DobjFov`: DA3 어림값, 사진 파일에 렌즈 정보가 있고 어림값과 크게 다르지 않으면 그 값), Pixal3D 조건 만들기(`DobjPixalCond`), 여러 장일 때 뼈대 고르기(`DobjPick`)와 걸음마다 사진 번갈아 보기(`DobjTurns`), 입힐 사진 넘기기(`DobjPics`)
  - `handler.py`: `warm` / `images` / `model` / `scene` 모드. 결과는 `/stream` 으로 1MB 이하 조각으로 보냄(10MB 한도 회피), GLB 텍스처는 JPEG 로 줄임. 끝난 작업의 사진·결과 파일은 워커에서 지움
  - `native/paint.c` → `bin/paint.so`: 사진 색 입히기에서 칸마다 도는 무거운 부분(C). 고치면 파일 맨 위 명령으로 다시 만들어 볼륨의 `bin/` 에도 올림
  - 운영 반영: 볼륨의 `dobj/` 파일만 바꿈(옛 파일은 `dobj/bak-날짜/`). `handler.py` 만 바뀌면 덮어쓰기만 하면 켜져 있던 워커도 다음 작업부터 새 코드를 읽음. `custom_nodes`·`bin` 도 바뀌면 workersMax 0 → 작업자가 비면 교체 → 2 (다시 접수되기까지 45초쯤 걸림)
  - `workflows.json`: ComfyUI 공식 템플릿(TRELLIS.2, Z-Image-Turbo)을 API 형식으로 바꾼 것. Pixal3D 로 만들 때 바뀌는 연결은 `handler.py` 의 `build`
- `tools/dobj.mjs`: 명령줄·다른 프로그램용 입구(Node 18+, 설치 없음). `DOBJ_KEY` 를 정하고 `node tools/dobj.mjs "보물 상자" -o chest.glb`, 사진은 `--image 앞.jpg --views 뒤.jpg,옆.jpg`, 배경은 `--scene "바닷가 마을" -o 폴더`, 옵션 `-q high`·`--faces 10000`
- `tools/post.py`: (선택) PC 의 Blender 로 LOD 뽑기. 앱만으로도 GLB/FBX/OBJ/STL/USDZ 를 내려받음

## 모델과 라이선스 (상업 사용 가능 여부)

| 모델 | 용도 | 라이선스 |
|---|---|---|
| Pixal3D (TencentARC) | 사진 1장 → 3D | MIT |
| TRELLIS.2 (microsoft) | 사진 여러 장 → 3D, 모양·색 VAE | MIT |
| Depth Anything 3 Small (ByteDance) | 사진 화각 | Apache-2.0 (Large 이상은 비상업이라 안 씀) |
| DINOv3 ViT-L (Meta) + NAF (valeo) | 그림 이해 | DINOv3 License (상업 사용 허용, 가중치 재배포 시 라이선스 동봉), NAF 는 Apache-2.0 |
| Z-Image-Turbo (Tongyi-MAI) | 글 → 그림 | Apache-2.0 |
| Qwen3-4B | 설명 다듬기 | Apache-2.0 |
| BiRefNet (Comfy-Org 재포장, 원본 ZhengPeng7/BiRefNet) | 배경 지우기 | 코드·가중치 MIT. 저자가 "공개 가중치는 상업 사용 가능, 학습 데이터 조건을 따로 지킬 필요 없음"이라고 밝힘(README, 이슈 #316). 출처 고지 유지 |
| ComfyUI | 실행 엔진 | GPL-3.0 (서버에서만 실행, 앱에 포함 안 함) |
| model-viewer / three.js | 앱의 3D 보기·내보내기 | Apache-2.0 / MIT |
| @comfyorg/fbx-exporter-three 1.0.2 (+fflate) | 앱의 FBX 내보내기 | MIT |
| three-gpu-pathtracer, three-mesh-bvh | 배경 사진 렌더 | MIT |
| meshoptimizer (gltfpack) | GLB 줄이기(서버) / 풀기(앱) | MIT |
| numba, llvmlite | UV 묶기 빠르게 | BSD-2 |
| PyTorch 2.11 cu130 | 서버 계산 | BSD-3 |
| Poly Haven 자산 | 배경 재질·하늘·나무·건물 | CC0 1.0 |

뺀 것: Hunyuan3D(한국 제외 조항), FLUX.3 klein·Qwen-Image-2.1(비상업/연구), nvdiffrast·RMBG(비상업), MoGe(Pixal3D 공식 틀의 화각 모델, 가중치가 CC BY-NC-SA).
