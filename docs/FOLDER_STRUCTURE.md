# TASS 폴더 안내

아래 명령은 프로젝트 루트 `D:\code\TASS`에서 실행한다.

## 실험

| 위치 | 내용 |
|---|---|
| [visual_motor_recording](../experiments/visual_motor_recording) | 현재 기본 실험. 시각 자극 자동·수동 기록, 회로 준비, 분석·재생, 이전 고정 경골 장치 |
| [l2_visual_leg](../experiments/l2_visual_leg) | L2→다리 운동뉴런 회로 추출, 초기 NeuPrint 경로 분석, 브라우저 시뮬레이터 |
| [limited_circuit_navigation](../experiments/limited_circuit_navigation) | 제한 시각 회로와 두 바퀴 MuJoCo 주행 실험 |
| [annotated_front_leg_mujoco](../experiments/annotated_front_leg_mujoco) | 주석 기반 앞다리 MuJoCo 실험 |
| [two_wheel_cart](../experiments/two_wheel_cart) | 두 바퀴 카트와 운동 디코더 |
| [flynn_rl_cart](../experiments/flynn_rl_cart) | FLYNN 카트 강화학습, 평가, 비교 실험 |

기본 기록 실험의 [설정 파일](../experiments/visual_motor_recording/experiment.json), [실행·분석 안내](../experiments/visual_motor_recording/FULL_CNS.md), [이전 경골 장치 설명](../experiments/visual_motor_recording/FULL_CNS_TIBIA_RIG.md)은 같은 폴더에 있다.

## 실행

| 명령 | 용도 |
|---|---|
| `.\run_auto_recording.cmd` | 시각 자극 자동 기록과 후처리 |
| `.\run_recording.cmd` | 수동 기록 |
| `.\check_experiment.cmd` | 기본 기록 설정 검사 |
| `.\validate_visual_signal_chain.cmd` | 기록된 시각 신호 경로 검사 |
| `.\experiments\l2_visual_leg\scripts\run_simulation.cmd` | L2 회로 브라우저 시뮬레이터 |
| `python experiments/limited_circuit_navigation/src/mujoco_navigation.py` | 제한 회로 주행 |

루트의 `scripts/`에서 기존 CMD·PowerShell 실행 경로를 계속 사용할 수 있다. Python 파일을 직접 실행할 때는 새 실험 폴더 경로를 사용한다.

## 공용 코드와 데이터

- `src/`에는 여러 실험에서 사용하는 공개 데이터 다운로드, CNS 모델, 신경전달물질·동역학 코드가 있다. 테스트는 `tests/`에서 실행한다.
- `data/`에는 공개 데이터와 몸체 자산이 있다. `full_cns/`, `visual_motor_circuit/`, `circuit_extract/`, `navigation_circuit/`, `L2_downstream_trace/`는 회로 데이터의 기존 경로다.
- `simulation_logs/`의 실행별 기록과 원본 소스 사본은 기존 위치에 있다. 루트의 `logs/`는 오류 로그에 사용한다.
- `docs/`의 JSON 파일은 이전 폴더 정리 당시의 이동·검증 기록이다.
