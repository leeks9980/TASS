# CNS 범위와 목표 방향 입력 비교

| 조건 | MaleCNS 그래프 | CNS 감각 입력 |
|---|---|---|
| `partial-vision` | 기존 시각→다리 운동 경로 | 시각 |
| `full-vision` | 로컬 `full_cns/` 전체 그래프 | 시각 |
| `full-vision-wind` | 같은 전체 그래프 | 시각 + 목표 상대각 |

세 조건은 기본 `config.json`을 공유한다. 광수용체 좌표와 앞다리 운동뉴런 body ID는 기존 경로 회로에서 가져와 그래프별 인덱스로 다시 매핑한다. FLYNN 업데이트 식, 공유 디코더, PPO, 보상, 커리큘럼과 시각 탐색 보조기 설정은 동일하다. 보조기는 세 조건 모두 시각만 사용한다. 전체 그래프에서는 기존 가중치 초기화가 전체 그래프의 입력 연결 합으로 정규화되므로 A–B 차이에는 이 효과도 포함된다.

방향 실험은 카트 기준 목표 각도 θ에 대해 두 입력 `cos(θ − π/4)` 및 `cos(θ + π/4)`를 만든다. MaleCNS에서 `cb_sensory / wind_gravity`로 주석된 JO-C 및 JO-E 뉴런을 `rootSide` 기준으로 묶어 각 신호를 해당 쪽의 감각 입력 항에 더한다. 이 인코딩은 비교 실험용 가정이다. 목표 거리와 충돌 정보는 방향 채널에 포함하지 않는다. B 조건에서는 해당 감각 입력이 0이다.

프로젝트 루트에서 같은 시드로 각 조건을 학습한다. 아래는 시드 7 예시다. 새 시드로 반복할 때 세 명령 모두 같은 숫자로 바꾼다.

```powershell
.\.venv\Scripts\python.exe .\experiments\flynn_rl_cart\train.py --condition partial-vision --seed 7
.\.venv\Scripts\python.exe .\experiments\flynn_rl_cart\train.py --condition full-vision --seed 7
.\.venv\Scripts\python.exe .\experiments\flynn_rl_cart\train.py --condition full-vision-wind --seed 7
```

로그는 `experiments/flynn_rl_cart/logs/comparison/<조건>/seed_<시드>/training.jsonl`에, 체크포인트는 `experiments/flynn_rl_cart/checkpoints/comparison/<조건>/seed_<시드>/`에 저장한다. 재개 시 같은 조건과 시드를 지정하고 `--resume`에 해당 `latest.pt`를 전달한다. GUI 평가는 예를 들어 다음과 같이 실행한다.

```powershell
.\.venv\Scripts\python.exe .\experiments\flynn_rl_cart\evaluate.py --condition full-vision-wind --seed 7 --stage 1
```

A–B는 시각만 주었을 때 회로 범위 차이, B–C는 전체 회로에서 목표 방향 입력의 효과를 본다. 자동 평가 로그의 `steps`, `stage`, `evaluation.success_rate`, `mean_directed_speed`를 같은 단계와 비슷한 스텝끼리 비교한다. 단계 승급 시점도 시드별로 비교할 수 있다.

로컬 전체 그래프에는 주석 없는 세그먼트를 포함한 약 8,840만 노드와 1억 5,186만 연결이 있다. 기본 16스텝 역전파에서 12GB GPU의 메모리 한계를 넘길 가능성이 높다. 하드웨어에 맞게 공통 설정을 조정한다면 세 조건 모두에 같은 설정을 적용한다. 전체 그래프 학습의 메모리 사용량과 동작은 아직 실행 검증하지 않았다.
