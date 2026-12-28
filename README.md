# Dominion Object

글이나 사진을 넣으면 텍스처가 입혀진 3D 모델(GLB)을 만들어 주는 앱입니다. PC와 폰에 설치해서 씁니다.

- 앱 주소: https://jake12733.github.io/dominion-object/
- PC(크롬·엣지): 주소를 열고 주소창 오른쪽 설치 아이콘 또는 앱 안의 [앱 설치]
- 안드로이드: [APK 받기](https://github.com/jake12733/dominion-object/releases/latest/download/dominion-object.apk) 후 설치, 또는 크롬으로 열고 [앱 설치]
- 아이폰: 사파리로 열고 공유 → 홈 화면에 추가 (AR 은 USDZ 로 바로 봄)

## 흐름

1. 글 입력 → AI 가 3D 에 맞는 그림 설명으로 다듬음(Qwen3-4B) → 그림 4장(Z-Image-Turbo)
2. 마음에 드는 그림 고르기 (또는 내 사진 올리기)
3. 3D 변환(TRELLIS.2): 배경 지우기 → 형태 → 세밀화 → 색 → 면 정리(UDF 리메시) → UV → 텍스처·노멀·AO 굽기
4. 앱에서 돌려 보기, AR, 높이(m) 맞춰 GLB·USDZ·OBJ·STL 내려받기, 보관함 저장

## 속도 (실측, 2026-12-29)

| 단계 | H100 서버리스 | A40 (개발 서버) |
|---|---|---|
| 그림 4장 (설명 다듬기 포함) | 15~18초 (새 워커 첫 회 28초) | 27초 |
| 3D 빠르게 (15만 면, 2K 텍스처) | 35~55초 + 받기 약 10초 | 75초 |
| 3D 고품질 (30만 면, 1536 해상도) | 96초 + 받기 약 20초 | 미측정 |
| 서버 깨우기 (FlashBoot) | 30~40초, 새 기계는 이미지 받기로 1~3분 | |

## 구조

- `docs/`: 앱(PWA). GitHub Pages 로 배포. 서버 키는 기기 안(localStorage)에만 저장
- 안드로이드 APK: PWABuilder(Bubblewrap, TWA)로 만든 것. 앱 연결 파일은 jake12733.github.io/.well-known/assetlinks.json
- `worker/`: RunPod 서버리스 워커. 이미지 `runpod/worker-comfyui:5.10.0-base` + 네트워크 볼륨 `dobj-fast`(CA-MTL-1 고성능, `/runpod-volume`)
  - `start.sh`: 새 ComfyUI(0.50) 코드·패키지 풀기, 볼륨(NFS 초당 2~4GB)의 모델을 복사 없이 바로 읽되 켜지는 동안 8갈래로 미리 읽기, ComfyUI·핸들러 실행
  - 모델은 모두 bf16 (TRELLIS.2 int8 은 A40 에서 2.5배 느리고 색이 탁해서 뺌)
  - `handler.py`: `warm` / `images` / `model` 모드. 결과는 `/stream` 으로 1MB 이하 조각으로 보냄(10MB 한도 회피), GLB 텍스처는 JPEG 로 줄임
  - `workflows.json`: ComfyUI 공식 템플릿(TRELLIS.2, Z-Image-Turbo)을 API 형식으로 바꾼 것
- `tools/post.py`: PC 의 Blender 로 실제 크기·바닥 원점·LOD·GLB/FBX/OBJ/STL 뽑기

## 모델과 라이선스 (상업 사용 가능 여부)

| 모델 | 용도 | 라이선스 |
|---|---|---|
| TRELLIS.2 (microsoft) | 그림 → 3D | MIT |
| DINOv3 ViT-L (Meta) | TRELLIS.2 의 그림 이해 | DINOv3 License (상업 사용 허용, 가중치 재배포 시 라이선스 동봉) |
| Z-Image-Turbo (Tongyi-MAI) | 글 → 그림 | Apache-2.0 |
| Qwen3-4B | 설명 다듬기 | Apache-2.0 |
| BiRefNet | 배경 지우기 | 가중치 MIT. 학습 데이터(DIS5K)는 비상업 조건이라 상업 출시 전 검토 필요 |
| ComfyUI | 실행 엔진 | GPL-3.0 (서버에서만 실행, 앱에 포함 안 함) |
| model-viewer / three.js | 앱의 3D 보기·내보내기 | Apache-2.0 / MIT |

뺀 것: Hunyuan3D(한국 제외 조항), FLUX.3 klein·Qwen-Image-2.1(비상업/연구), nvdiffrast·RMBG(비상업).
