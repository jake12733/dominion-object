# Dominion Object

글이나 사진을 넣으면 텍스처가 입혀진 3D 모델(GLB)을 만들어 주는 앱입니다. PC와 폰에 설치해서 씁니다.

- 앱 주소: https://jake12733.github.io/dominion-object/
- PC(크롬·엣지): 주소를 열고 주소창 오른쪽 설치 아이콘 또는 앱 안의 [앱 설치]
- 안드로이드: 크롬으로 열고 [앱 설치], 또는 Releases 의 APK
- 아이폰: 사파리로 열고 공유 → 홈 화면에 추가 (AR 은 USDZ 로 바로 봄)

## 흐름

1. 글 입력 → AI 가 3D 에 맞는 그림 설명으로 다듬음(Qwen3-4B) → 그림 4장(Z-Image-Turbo)
2. 마음에 드는 그림 고르기 (또는 내 사진 올리기)
3. 3D 변환(TRELLIS.2): 배경 지우기 → 형태 → 세밀화 → 색 → 면 정리(UDF 리메시) → UV → 텍스처·노멀·AO 굽기
4. 앱에서 돌려 보기, AR, 높이(m) 맞춰 GLB·USDZ·OBJ·STL 내려받기, 보관함 저장

## 속도 (실측, 2026-12-29)

| 단계 | H100 서버리스 | A40 |
|---|---|---|
| 그림 4장 (설명 다듬기 포함) | 18초 | 27초 |
| 3D (빠르게, 15만 면, 2K 텍스처) | 44초 (+받기 13초) | 약 140초 |
| 처음 깨울 때 | 1~3분 (데이터센터에 따라) | |

## 구조

- `docs/`: 앱(PWA). GitHub Pages 로 배포. 서버 키는 기기 안(localStorage)에만 저장
- `worker/`: RunPod 서버리스 워커. 이미지 `runpod/worker-comfyui:5.10.0-base` + 전역 볼륨 `/runpod-volume/dobj`
  - `start.sh`: 새 ComfyUI(0.50) 코드·패키지 풀기, 모델을 로컬 디스크로 8갈래 동시 복사, ComfyUI·핸들러 실행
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
| BiRefNet | 배경 지우기 | MIT |
| ComfyUI | 실행 엔진 | GPL-3.0 (서버에서만 실행, 앱에 포함 안 함) |
| model-viewer / three.js | 앱의 3D 보기·내보내기 | Apache-2.0 / MIT |

뺀 것: Hunyuan3D(한국 제외 조항), FLUX.3 klein·Qwen-Image-2.1(비상업/연구), nvdiffrast·RMBG(비상업).
