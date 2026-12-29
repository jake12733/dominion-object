# Dominion Object

글이나 사진을 넣으면 텍스처가 입혀진 3D 모델(GLB)을 만들고, 글로 배경(지형·하늘·물·숲·건물)까지 만들어 한 화면에서 보고 고치고 사진처럼 렌더하는 앱입니다. PC와 폰에 설치해서 씁니다. 실행할 때 Blender·Unreal 은 쓰지 않습니다(도미니온 엔진).

- 앱 주소: https://jake12733.github.io/dominion-object/
- PC(크롬·엣지): 주소를 열고 주소창 오른쪽 설치 아이콘 또는 앱 안의 [앱 설치]
- 안드로이드: [APK 받기](https://github.com/jake12733/dominion-object/releases/latest/download/dominion-object.apk) 후 설치, 또는 크롬으로 열고 [앱 설치]
- 아이폰: 사파리로 열고 공유 → 홈 화면에 추가 (AR 은 USDZ 로 바로 봄)

## 흐름

1. 글 입력 → 한국어면 먼저 짧게 직역(같은 소리 다른 뜻 낱말을 물건 뜻으로: 시험 20개 중 맞게 읽음 10 → 16) → AI 가 3D 에 맞는 그림 설명으로 다듬음(Qwen3-4B) → 그림 4장(Z-Image-Turbo)
2. 마음에 드는 그림 고르기 (또는 내 사진 올리기. 같은 물건을 앞·뒤·옆에서 찍은 사진을 최대 4장 한꺼번에 고르면 안 보이는 쪽도 본 대로 만듦)
3. 3D 변환(TRELLIS.2): 배경 지우기 → 형태 → 세밀화 → 색 → 면 정리(UDF 리메시) → UV → 텍스처·노멀·AO 굽기
4. 앱에서 돌려 보기, AR, 높이(m) 맞춰 GLB·FBX·USDZ·OBJ·STL 내려받기, 보관함 저장
5. 면 수 고르기: 기본(빠르게 15만·고품질 30만) / 1만(모바일 게임) / 5만 / 30만 / 100만. 줄여도 자잘한 요철은 노멀맵에 남음
6. 보관함 [백업 파일로 저장]·[백업 불러오기]: 계정 없이 파일 하나(.dobj)로 모델·배경을 다른 기기에 옮김

배경([배경] 탭):

1. 글 → Qwen3-4B 가 장면 설계(JSON: 지형 종류, 바닥, 하늘, 안개, 숲 밀도, 물체 목록). 지형은 해안·호수·섬·산·평지·눈산에 더해 사막 모래언덕·강 골짜기·해변·메사(협곡)·농지·마을
2. `engine/compose.py`(numpy·PIL·scipy, 0.2~0.7초)가 지형 높이·섞임 지도·나무/풀/바위 배치를 만듦. 마을은 길·광장·집·울타리·가로등·우물, 농지는 농가·밭·건초, 강에는 강폭에 맞춘 다리를 저절로 놓고, 물에 걸친 물체는 가까운 마른 땅으로 옮김
3. 자산 목록에 없는 물체는 위 3D 엔진(TRELLIS.2)으로 바로 만들어 넣음 (빠르게 1개, 정교하게 4개)
4. 앱의 `docs/engine`(three.js)이 PBR 재질, HDRI 하늘빛, 그림자, AO, 블룸, 톤 매핑, 안개, 물, GPU 인스턴싱 숲으로 보여 주고, 이동·회전·크기·복제·삭제, 시간·안개 조절, 경로 추적 사진 렌더(three-gpu-pathtracer), GLB 내보내기를 함. [지금 물체 넣기]로 만든 물체를 장면에 바로 넣음

## 속도 (실측, 2026-12-29 오후, H100 서버리스, 서버가 켜져 있을 때, 받기 포함)

| 일 | 도미니온 | 참고: Tripo H3.5 |
|---|---|---|
| 그림 4장 (설명 다듬기 포함) | 20~26초 | |
| 3D 빠르게 (2K 텍스처, meshopt 로 4~5MB) | 30~37초 (새 워커 첫 회 55~60초) | 약 115초 |
| 3D 고품질 (30만 면, 1536 리메시로 노멀·AO 굽기) | 60~75초 | 약 115초 |
| 3D 사진 여러 장 (앞·뒤 2장 / 앞·뒤·옆 3장, 빠르게) | 39초 / 54초 | 약 115초(다중 사진) |
| 3D 면 1만 (모바일 게임용, 빠르게) | 31초, 2.0MB | |
| 배경 빠르게 (새 물체 1개 포함) | 46~56초 (새 기계 첫 회 2~4분) | 없음 |
| 배경 정교하게 (새 물체 3~4개 포함) | 약 3분 (물체가 복잡할수록 김) | 없음 |
| 서버 깨우기 (FlashBoot) | 25~35초, 새 기계는 최대 90초 | |

사진 여러 장: 사진마다 배경을 지우고 조건을 만들어 한 목록으로 묶으면 매 걸음 모든 사진의 예측을 평균함(TRELLIS 다중 사진 multidiffusion, 앞 사진 가중치 2). 토큰을 이어 붙이는 방식은 앞면이 망가져서 뺌. 시험(Poly Haven CC0 TV·8mm 카메라를 4방향 렌더): 1장일 때 지어내던 옆 라벨·뒤 렌즈가 사라지고 실제 뒤판·태엽 손잡이가 나옴. 비교 그림은 저장소에 없음(작업 기록 참고).

빨라진 이유: torch 2.11+cu130 (드라이버 580 이상일 때 볼륨의 `cu130.tar.zst` 로 바꿔 끼움, 아니면 원래 cu128), 미리보기·UV 그림 노드 빼기, numba UV 묶기(16스레드), H100 에서 모델 GPU 상주(`--highvram`), GLB 를 gltfpack(meshopt) 로 1/3 크기로 보내기.

비용 (H100 서버리스 시간당 5.89달러 기준): 3D 빠르게 1개 계산 시간 약 0.05달러, 고품질 약 0.10달러. 한 개만 만들고 쉬면 켜지기·대기 2분까지 쳐서 약 0.3달러. Tripo Pro 는 1개 약 0.46달러.

## 구조

- `docs/`: 앱(PWA). GitHub Pages 로 배포. 서버 키는 기기 안(localStorage)에만 저장
  - `docs/scene.html`, `docs/engine/*.js`: 도미니온 엔진(장면 보기·편집·사진 렌더). 앱 안에서는 `scene.html?embed=1` 로 끼워 씀. 규약은 `engine/README.md`
  - `docs/assets/`: CC0 자산 225MB(Poly Haven 모델·땅 재질 16종·HDRI 6종, 직접 만든 집 4종·헛간·창고·노점·우물·울타리·다리·폐허·수레·건초·선인장도 CC0). `assets/lite/` 는 폰용 가벼운 판(모델 그림 512, 땅 1K, HDRI 1K): 폰 첫 내려받기 7~20MB(마을 실측 15MB), 예전 28~32MB
  - `docs/scenes/`: 예시 장면 9개(coast·camping·snowcastle·desert·valley·village·beach·mesa·farmland, 예: `scene.html?s=scenes/village/`). 사진 렌더는 실시간과 같은 높이 안개, 풀 45m·덤불 90m까지(RTX 4060 64표본 14~36초)
- `engine/`: 서버의 장면 설계 엔진 `compose.py`, 자산 목록 `library.json`, LLM 지시문 `spec_prompt.md`, 자산 다시 만들기 도구(실행에는 필요 없음)
- 안드로이드 APK: PWABuilder(Bubblewrap, TWA)로 만든 것. 앱 연결 파일은 jake12733.github.io/.well-known/assetlinks.json
- `worker/`: RunPod 서버리스 워커. 이미지 `runpod/worker-comfyui:5.10.0-base` + 네트워크 볼륨 `dobj-fast`(CA-MTL-1 고성능, `/runpod-volume`)
  - `start.sh`: 새 ComfyUI(0.50) 코드·패키지 풀기, 볼륨(NFS 초당 2~4GB)의 모델을 복사 없이 바로 읽되 켜지는 동안 8갈래로 미리 읽기, ComfyUI·핸들러 실행
  - 모델은 모두 bf16 (TRELLIS.2 int8 은 A40 에서 2.5배 느리고 색이 탁해서 뺌. fp8 은 이 판 TRELLIS 에서 오류)
  - `custom_nodes/dobj_fix.py`: cu130 에서 Qwen 글 생성이 cuDNN 오류로 멈추는 것 피하기(SDPA 에서 cuDNN 빼기)
  - `handler.py`: `warm` / `images` / `model` / `scene` 모드. 결과는 `/stream` 으로 1MB 이하 조각으로 보냄(10MB 한도 회피), GLB 텍스처는 JPEG 로 줄임
  - `workflows.json`: ComfyUI 공식 템플릿(TRELLIS.2, Z-Image-Turbo)을 API 형식으로 바꾼 것
- `tools/dobj.mjs`: 명령줄·다른 프로그램용 입구(Node 18+, 설치 없음). `DOBJ_KEY` 를 정하고 `node tools/dobj.mjs "보물 상자" -o chest.glb`, 사진은 `--image 앞.jpg --views 뒤.jpg,옆.jpg`, 배경은 `--scene "바닷가 마을" -o 폴더`, 옵션 `-q high`·`--faces 10000`
- `tools/post.py`: (선택) PC 의 Blender 로 LOD 뽑기. 앱만으로도 GLB/FBX/OBJ/STL/USDZ 를 내려받음

## 모델과 라이선스 (상업 사용 가능 여부)

| 모델 | 용도 | 라이선스 |
|---|---|---|
| TRELLIS.2 (microsoft) | 그림 → 3D | MIT |
| DINOv3 ViT-L (Meta) | TRELLIS.2 의 그림 이해 | DINOv3 License (상업 사용 허용, 가중치 재배포 시 라이선스 동봉) |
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

뺀 것: Hunyuan3D(한국 제외 조항), FLUX.3 klein·Qwen-Image-2.1(비상업/연구), nvdiffrast·RMBG(비상업).
