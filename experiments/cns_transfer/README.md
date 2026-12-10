# CNS 추적 정책과 구동기 분리 실험

## 실험 구조

양안 카메라가 같은 MuJoCo 장면에서 바닥·벽·기둥·구체를 렌더링합니다. `stereo.py`가 눈마다 수용체의 행 순서와 행 안의 좌우 순서를 유지하면서 패치 중심을 카메라 프레임 전체에 펼칩니다. 각 수용체는 중심 주변 픽셀의 평균 밝기를 받으며, `patch_radius_px`로 겹치는 범위를 바꿀 수 있습니다. 수용체 개수와 CNS 연결은 기존 partial CNS 자료를 사용합니다. 시각화의 CNS 영상은 실제 수용체 값을 각 셀에 채워 재구성합니다.

실험 전용 `arena.xml`은 구체 표면의 자체 발광을 높이고, 바닥·벽의 밝기와 반사를 낮춥니다. `vision.target_emission`으로 표면 발광을 조정합니다. 학습은 두 카메라의 일반 영상만 사용하며 광원 대비를 위해 별도 렌더 패스를 추가하지 않습니다. 센서 매핑이 바뀌었으므로 이전 센서 체크포인트는 재개용으로 사용할 수 없습니다.

`learning.py`는 기존 FLYNN 순환식을 유지합니다. 좌우 운동뉴런 집단 출력에서 고정된 중립값을 빼고 배율을 적용한 뒤 평균과 차이를 전진·회전 명령으로 읽습니다. PPO는 CNS의 source gain, leak, bias와 학습용 critic을 갱신합니다. critic에만 표적 상대 위치가 들어갑니다. 명령 변환 규칙과 탐색 표준편차는 학습 중 고정하며, 시각 보조기는 사용하지 않습니다.

`pursuit.py`의 `kinematic` 몸체는 전진·회전 명령으로 위치와 방향만 갱신합니다. 에피소드마다 몸체의 반응 속도와 지연을 샘플링합니다. `cart` 평가에서는 같은 명령을 고정된 차동 구동 공식으로 바퀴 속도로 바꿉니다. 이때 CNS는 체크포인트에서 불러와 평가만 합니다. 몸체별 성공률을 분리해서 기록하며, 카트와 다른 종류의 보행기 사이의 전이는 이번 코드의 평가 범위 밖입니다.

## 준비

기존 `flynn_rl_cart`와 같은 Python 환경 및 partial CNS 데이터 묶음(`visual_motor_circuit/`)이 필요합니다. 데이터에는 CNS 그래프, 주석, 신경전달물질 자료, 광수용체 매핑이 포함되어야 합니다. 학교 서버는 EGL을 사용할 수 있는 MuJoCo 환경과 Jupyter 커널이 필요합니다. 장치·렌더링 백엔드 설정을 바꿀 때는 커널을 재시작합니다.

## 집

TASS 루트에서 PowerShell로 실행합니다. 실험 설정은 `home/config.json` 한 곳에 있습니다.

```powershell
.\.venv\Scripts\python.exe .\experiments\cns_transfer\home\view_vision.py
.\.venv\Scripts\python.exe .\experiments\cns_transfer\home\view_vision.py --checkpoint
.\.venv\Scripts\python.exe .\experiments\cns_transfer\home\train.py
.\.venv\Scripts\python.exe .\experiments\cns_transfer\home\train.py train --resume .\experiments\cns_transfer\runs\home_stereo_v2\latest.pt
.\.venv\Scripts\python.exe .\experiments\cns_transfer\home\train.py evaluate
```

`train.py`를 인수 없이 실행하면 새 학습이 시작됩니다. 명시적으로 `train`을 붙이는 명령도 사용할 수 있습니다.

`view_vision.py`는 체크포인트 없이 카메라 원본과 실제 CNS 입력을 같이 띄웁니다. 방향키로 구체를 옮기고 `R`로 초기화할 수 있습니다. 어떤 픽셀을 모으는지는 공통 파일 `stereo.py`에 구현되어 있습니다.

`view_vision.py --checkpoint`는 저장 폴더의 `latest.pt`로 카트가 주행하는 모습, 이동 경로, 양쪽 눈 입력을 보여줍니다. 창에서 `Space`로 시작·일시정지하고, `R`로 다시 시작할 수 있습니다. 기본 표적 배치 난이도는 저장 스텝의 단계이며, 예를 들어 `--stage 1`로 바꿀 수 있습니다. 바퀴 없는 이동체를 보려면 `--body kinematic`을 추가합니다. `train.py evaluate`는 숫자로 성공률을 기록하는 별도 명령입니다.

## 학교 서버

`school_server/train.ipynb`의 기본 `ACTION = 'check'`는 데이터 경로, 선택한 GPU의 희소 연산 및 역전파, 병렬 환경 각각의 첫 카메라 렌더링을 확인합니다. 진단이 통과하면 `ACTION = 'train'`으로 바꿉니다. 기본 `parallel_envs=8`에서는 환경마다 전용 렌더링 스레드가 있고, 하나의 CNS 정책이 경험을 모읍니다. 새 실행에서 메모리나 렌더링 오류가 난다면 먼저 `parallel_envs=1`로 진단할 수 있습니다. 재개에는 저장 시점과 같은 병렬 환경 수가 필요합니다.

이전 서버 로그의 CUDA/A100과 환경 8개 구성을 참고했습니다. 이전 실행은 광선 센서라 EGL 렌더러를 사용하지 않았습니다. 새 실험은 전체 장면을 렌더링하므로 CUDA 학습 장치(`device`)와 카메라 렌더링 장치(`egl_device_id`)가 별도로 설정됩니다. `egl_device_id=None`은 서버의 기존 환경 변수나 EGL 기본 선택을 따릅니다. EGL을 사용할 수 없고 OSMesa가 설치되어 있다면 백엔드를 `osmesa`로 바꿔 진단할 수 있습니다. 장치·백엔드를 바꾸면 커널을 재시작하세요. 기존 GPU 온도 감시기는 서버 실행기에서 관리되었으며 이 노트북에는 그 실행기가 포함되어 있지 않습니다.

재개할 때는 `RESUME`에 체크포인트 경로를, 평가할 때는 `ACTION = 'evaluate'`를 설정합니다. 상대 체크포인트 경로는 실험 폴더 기준입니다.

## 결과와 중단

첫 PPO 업데이트 직후, 설정된 저장 간격 이후 완료된 업데이트마다, 마지막 업데이트 뒤에 `latest.pt`를 원자적으로 교체합니다. 강제 종료 시에는 마지막으로 완료된 체크포인트부터 재개합니다. 학습 로그는 `training.jsonl`, 두 몸체의 평가는 `evaluation.jsonl`에 기록합니다. 학습 로그에는 개별 에피소드의 성공 여부와 최근 100회 성공률, 행동 포화 비율을 함께 남깁니다. 저장 파일과 로그는 `runs/` 아래에 있으며 Git 대상에서 제외됩니다.

집 PowerShell에서는 진행 바를 같은 줄에 덮어쓰고, 서버의 Jupyter에서는 하나의 텍스트 출력 영역만 갱신합니다. 저장·재개·종료 메시지는 새 줄로 남습니다. 화면의 최근 100회·200회 성공률은 표본 수가 찰 때부터 표시합니다. 이전 형식의 체크포인트에는 최근 최대 100회가 들어 있으므로 재개 후에는 200회 표본이 다시 찰 때까지 집계 중으로 표시됩니다.
