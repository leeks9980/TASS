# CNS 추적 정책과 구동기 분리 실험

## 실험 구조

양안 카메라가 같은 MuJoCo 장면에서 바닥·벽·구체를 렌더링합니다. `stereo.py`에서 각 광수용체의 기존 좌표를 중심으로 주변 픽셀 밝기를 평균합니다. `patch_radius_px`로 패치 반경을 조절하며, 가까운 수용체끼리는 패치가 겹칩니다. 광수용체 배열과 운동뉴런 집단은 기존 partial CNS 자료를 사용합니다.

`learning.py`는 기존 FLYNN 순환식을 유지합니다. 좌우 운동뉴런 집단 출력에서 고정된 중립값을 빼고 배율을 적용한 뒤 평균과 차이를 전진·회전 명령으로 읽습니다. PPO는 CNS의 source gain, leak, bias와 학습용 critic을 갱신합니다. critic에만 표적 상대 위치가 들어갑니다. 명령 변환 규칙과 탐색 표준편차는 학습 중 고정하며, 시각 보조기는 사용하지 않습니다.

`pursuit.py`의 `kinematic` 몸체는 전진·회전 명령으로 위치와 방향만 갱신합니다. 에피소드마다 몸체의 반응 속도와 지연을 샘플링합니다. `cart` 평가에서는 같은 명령을 고정된 차동 구동 공식으로 바퀴 속도로 바꿉니다. 이때 CNS는 체크포인트에서 불러와 평가만 합니다. 몸체별 성공률을 분리해서 기록하며, 카트와 다른 종류의 보행기 사이의 전이는 이번 코드의 평가 범위 밖입니다.

## 준비

기존 `flynn_rl_cart`와 같은 Python 환경 및 partial CNS 데이터 묶음(`visual_motor_circuit/`)이 필요합니다. 데이터에는 CNS 그래프, 주석, 신경전달물질 자료, 광수용체 매핑이 포함되어야 합니다. 학교 서버는 EGL을 사용할 수 있는 MuJoCo 환경과 Jupyter 커널이 필요합니다. 장치·렌더링 백엔드 설정을 바꿀 때는 커널을 재시작합니다.

## 집

TASS 루트에서 PowerShell로 실행합니다. 실험 설정은 `home/config.json` 한 곳에 있습니다.

```powershell
.\.venv\Scripts\python.exe .\experiments\cns_transfer\home\view_vision.py
.\.venv\Scripts\python.exe .\experiments\cns_transfer\home\train.py train
.\.venv\Scripts\python.exe .\experiments\cns_transfer\home\train.py train --resume .\experiments\cns_transfer\runs\home\latest.pt
.\.venv\Scripts\python.exe .\experiments\cns_transfer\home\train.py evaluate
```

`view_vision.py`는 체크포인트 없이 카메라 원본과 실제 CNS 입력을 같이 띄웁니다. 방향키로 구체를 옮기고 `R`로 초기화할 수 있습니다. 어떤 픽셀을 모으는지는 공통 파일 `stereo.py`에 구현되어 있습니다.

## 학교 서버

`school_server/train.ipynb`에서 첫 코드 셀의 `CONFIG`를 수정하고 실행 셀을 실행합니다. 기본 `parallel_envs=8`에서는 각각의 렌더링 스레드가 환경 하나를 처리하고, 하나의 정책이 그 경험을 모아서 학습합니다. `device`에는 `cuda:0`처럼 장치를 지정할 수 있습니다. 병렬 환경 수나 장치를 조정할 수 있지만, 재개할 때 병렬 환경 수는 저장 시점과 같아야 합니다.

재개할 때는 `RESUME`에 체크포인트 경로를, 평가할 때는 `ACTION = 'evaluate'`를 설정합니다. 상대 체크포인트 경로는 실험 폴더 기준입니다.

## 결과와 중단

첫 PPO 업데이트 직후, 설정된 저장 간격 이후 완료된 업데이트마다, 마지막 업데이트 뒤에 `latest.pt`를 원자적으로 교체합니다. 강제 종료 시에는 마지막으로 완료된 체크포인트부터 재개합니다. 학습 로그는 `training.jsonl`, 두 몸체의 평가는 `evaluation.jsonl`에 기록합니다. 학습 로그에는 개별 에피소드의 성공 여부와 최근 100회 성공률, 행동 포화 비율을 함께 남깁니다. 저장 파일과 로그는 `runs/` 아래에 있으며 Git 대상에서 제외됩니다.
