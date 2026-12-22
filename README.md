<h1 align="center">WorldLab</h1>

<p align="center"><strong>A Playable World for Embodied AI</strong></p>

<p align="center">게임처럼 세계를 구성하고, 탐험하고, 데이터를 수집하며 AI와 로봇을 실험하는 가상 연구 환경</p>

<p align="center">
  <strong>같은 블록, 같은 목표. 실패한 곳에서 시연을 50개 더 모으면 어떻게 달라질까요?</strong>
</p>

<p align="center">
  <a href="https://github.com/donghyun8/WorldLab/releases/download/phase-b-complete/phase-b.mp4"><img src="media/phase-b.gif" width="960" alt="같은 배치에서 기존 Dual 17은 블록을 목표 옆에 두고, 실패 지점 주변 시연을 추가한 M2는 녹색 링 안에 놓습니다. 최종 수평 오차는 각각 47.66 mm와 5.83 mm입니다."></a>
  <br>
  <a href="https://github.com/donghyun8/WorldLab/releases/download/phase-b-complete/phase-b.mp4"><strong>Studio 원본 영상 받기 · 22.85초 · 1080p</strong></a>　·　<a href="#실패한-위치에서-다시-수집하기">실험 조건과 실패 분석</a>
</p>

학습 범위를 25 mm 벗어난 곳에 블록을 놓자 로봇이 목표를 놓쳤습니다. 그 주변에서 시연 50개를 수집해 다시 학습한 뒤 같은 배치에서 실행했습니다. 최종 수평 오차는 **47.66 mm에서 5.83 mm**로 줄었고, 블록은 목표 안에서 420 ms 동안 안정적으로 멈췄습니다.

**다른 배치에서도 통할까요?** 위 장면을 제외하고 모델마다 동일한 100개 배치에서 시험했습니다.

| 두 카메라를 쓰는 ACT | 기존 영역 50회 | 확장 영역 50회 |
|---|---:|---:|
| M0 · 기존 시연 150개 | 50/50 (100%) | 1/50 (2%) |
| M1 · 기존 영역에서 50개 추가 | 45/50 (90%) | 0/50 (0%) |
| M2 · 실패 지점 주변에서 50개 추가 | 48/50 (96%) | **45/50 (90%)** |

M1과 M2는 모두 시연 200개로 4,000번씩 학습했습니다. 추가 시연을 수집한 위치가 달랐습니다. 학습 초기화는 한 가지로 고정했습니다.

<p align="center">
  <a href="#motivation">Motivation</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#auto-capture">Auto Capture</a> ·
  <a href="#dataset-inventory">Dataset</a> ·
  <a href="#model-deployment">Deploy</a> ·
  <a href="#perception-experiment">Experiment</a> ·
  <a href="#physical-environment">Physics</a> ·
  <a href="#robot-grasping">Grasping</a> ·
  <a href="#robot-demonstrations">Demonstrations</a> ·
  <a href="#vision-act">Vision ACT</a> ·
  <a href="#openusd-and-simready">OpenUSD &amp; SimReady</a> ·
  <a href="#embodied-ai">Embodied AI</a> ·
  <a href="#getting-started">Getting Started</a>
</p>

## Motivation

Computer Vision과 Robotics를 공부하면서 다양한 알고리즘을 직접 구현하고 검증할 수 있는 환경이 필요하다고 느꼈습니다.

예를 들어 물체 검출 모델이 빨간 블록을 놓쳤을 때, 카메라의 위치 때문인지, 조명이 달라져서인지, 앞에 놓인 물체에 가려져서인지 궁금해집니다. 원인을 확인하려면 같은 장면으로 돌아가 한 가지 조건만 바꿔 가며 다시 촬영해야 합니다. 이때 블록이 실제로 얼마나 보였는지 비교할 수 있는 기준 데이터(Ground Truth)도 필요합니다.

현실에서 이런 실험을 반복하려면 센서와 로봇을 준비하고, 물체의 자세와 카메라 구도를 매번 재현해야 합니다. 가상 공간에서 물체의 3차원 구조, 카메라의 투영 관계, 좌표계와 물리적 움직임을 일관되게 유지할 수 있다면 그중 많은 문제를 직접 실험해 볼 수 있습니다.

**그런 세계를 게임처럼 자유롭게 구성하고 활용할 수 있다면 어떨까?**

WorldLab은 이 질문에서 시작했습니다.

## A Playable Research Environment

<p align="center">
  <img src="media/worldlab.gif" width="800" alt="작업장을 지나 빨간 블록을 옮기고 기울인 뒤 카메라에서 RGB, 깊이, 물체별 마스크를 차례로 확인하는 모습">
  <br>
  <sub>Studio 01에서 작업대로 이동해 블록을 배치하고 센서 화면을 확인하는 과정입니다. 실제 실행 화면을 편집했습니다.</sub>
</p>

작업장을 돌아다니다가 실험하고 싶은 물체를 발견하면 직접 옮기고 돌려 봅니다. 카메라를 눈높이에서 작업대 가까이로 낮춰 보고, 원하는 구도를 잡으면 물체의 배치와 카메라 시점을 함께 저장합니다. 같은 장면을 다시 불러와 다른 조건으로 촬영할 수도 있습니다.

게임처럼 조작할 수 있게 만든 이유는 실험을 떠올린 순간부터 첫 데이터를 얻기까지의 과정을 짧게 만들고 싶었기 때문입니다. 지금은 **Studio 01의 네 물체를 직접 배치하고, 게임과 Python에서 같은 방식으로 센서 데이터를 수집**할 수 있습니다.

## Architecture

WorldLab은 물리 시뮬레이션을 담당하는 **MuJoCo**와 실시간 3D 게임 엔진인 **Godot**를 Python으로 연결합니다.

```mermaid
flowchart LR
    A["OpenUSD · Grasping Block"] -->|SimReady validation| B["Compiled Asset"]
    B --> S["Scene Manifest"]
    S --> M["MuJoCo"]
    S --> G["Godot"]
    P["Python Controller"] -->|Action| M
    M -->|State Snapshot| G
    G -->|RGB · Depth · Instance ID| P
    G --> U["Gameplay & Interaction"]
    U -->|Commands| P
    P -->|Validate & Save| D["Dataset"]
```

| 구성 | 역할 |
| --- | --- |
| **MuJoCo · Physics** | 물체의 위치와 회전, 로봇의 관절과 구동기, 충돌과 접촉, 시뮬레이션 시간을 계산합니다. |
| **Godot · Rendering & Interaction** | 작업장을 그리고 탐색과 편집에 필요한 입력을 받습니다. 같은 장면에서 카메라 영상, 깊이와 물체별 마스크를 생성합니다. |
| **Python · AI & Experimentation** | 두 엔진의 상태를 동기화하고 실험 조건을 적용합니다. 센서 관측으로 제어 명령을 계산하고 수집한 데이터를 검증해 저장합니다. |

### One World, One Physical State

두 엔진은 하나의 Scene Manifest에서 출발합니다. 사용자가 물체를 옮기면 Python이 배치 가능 여부를 검사하고 MuJoCo의 물리 상태에 반영합니다. Godot은 해당 시점의 위치와 자세를 담은 State Snapshot을 받아 그립니다.

촬영할 때는 RGB, 깊이, Instance ID가 같은 시뮬레이션 시점과 카메라 설정에 속하는지 확인합니다. 덕분에 움직이는 물체도 사진에 찍힌 순간의 자세와 연결할 수 있습니다.

## Perception & Ground Truth

| 관측값 | 저장 내용 |
| --- | --- |
| RGB | `rgb.png` · 카메라 컬러 영상 |
| Metric Depth | `depth.png` · 카메라 광축 방향의 깊이, 16비트 정수, 단위 mm, 무효값 0 |
| Instance ID | `instance_id.png` · 픽셀별 물체 식별자, 16비트 정수, 배경 0 |
| Object Pose | `frame.json` · 움직이는 물체의 3차원 위치와 회전 |
| Calibration | `frame.json` · 카메라 내부 파라미터와 세계 좌표에서 카메라 광학 좌표로의 변환 |

예를 들어 카메라와 빨간 블록을 고정한 채 앞쪽의 노란 큐브를 옆으로 움직여 보았습니다. 블록이 차지하는 픽셀 수는 **3,660개에서 990개로** 줄었습니다. 마스크로 구한 바운딩 박스도 화면에 보이는 부분만큼 좁아졌습니다. 완전히 가려진 시점은 대상이 보이지 않았다는 기록을 남기고 수집에서 제외했습니다.

이렇게 얻은 데이터로 물체 검출, 분할, 6D 자세 추정과 3차원 복원 알고리즘이 어떤 조건에서 오차를 내는지 비교할 수 있습니다.

## Auto Capture

물체를 선택하고 `G`를 누르면 현재 배치에서 자동 촬영을 시작할 수 있습니다. 첫 유효 시점을 미리 보고 촬영 수량, 해상도, 저장 채널, 난수 시드와 용량 한도를 지정합니다. 수집을 멈추거나 끝낸 뒤에는 원래 작업대로 돌아옵니다.

<p align="center">
  <img src="media/auto-capture.gif" width="800" alt="Auto Capture에서 빨간 블록을 미리 보고 수집을 일시정지했다가 재개한 뒤 저장된 여러 구도의 RGB 사진을 확인하는 모습">
  <br>
  <sub>Scene 모드에서 빨간 블록을 대상으로 96장을 수집한 과정과 그중 일부입니다.</sub>
</p>

| 모드 | 실험 조건 |
| --- | --- |
| [Orbit](examples/orbit.json) | 물체 중심을 기준으로 카메라 거리, 방위각, 고도각과 조준 방향을 바꿉니다. |
| [Scene](examples/scene.json) | 카메라와 물체의 위치·회전, 조명 세기, 대상 색상을 지정한 범위에서 바꿉니다. |
| [Condition](examples/condition.json) | 기준 장면에서 조명, 색상, 거리, 회전, 가림 물체의 위치 중 한 가지만 바꿉니다. |

게임과 [Python SDK](sdk/capture.py)는 같은 수집 코드를 사용합니다. 기준 배치, 시드, 샘플 순서, 실제 적용된 값과 거부 사유를 기록해 같은 조건을 다시 구성할 수 있습니다. Auto Capture 작업대는 무중력 환경이며 각 촬영 시점에 물체를 독립적으로 재배치합니다.

## Dataset Inventory

빨간 블록 앞에 상자를 놓고 조금씩 옆으로 움직이면, 블록의 보이는 면적은 얼마나 달라질까요? **Build에서 `I`** 를 누르면 방금 찍은 사진을 넘기면서 RGB, 깊이, 물체별 마스크와 검출 박스를 같은 구도에서 확인할 수 있습니다.

<p align="center">
  <img src="media/inventory.jpg" width="800" alt="주황색 상자에 일부 가려진 빨간 블록과 가시 영역 박스, 물체 자세와 카메라 보정값이 보이는 Dataset Inventory">
  <br>
  <sub>이 사진에서 빨간 블록은 3,430픽셀만 보입니다. 박스는 마스크에 남은 부분을 감쌉니다.</sub>
</p>

- **찾기** · 컬렉션을 선택하고 `pixels=1:1000` 또는 `sun=2:3 distance=0.7:1.0`을 입력한 뒤 Apply를 누릅니다. 대상이 전혀 보이지 않는 장면은 수집할 때 **keep hidden**을 선택하고 `negative=only`로 찾습니다.
- **확인** · 왼쪽 요약 위에 마우스를 올리면 수집 설정을 볼 수 있습니다. 오른쪽에는 대상의 세계 좌표와 회전, 카메라 내부·외부 파라미터가 표시됩니다. Stats로 검색에 맞는 전체 데이터 분포를 확인합니다.
- **내보내기** · 적용한 검색 조건에 맞는 **모든 컬렉션**을 대상으로 Split and export를 누릅니다. 기본 분할은 같은 배치, 같은 Split group, 동일 RGB를 함께 묶습니다. 세 그룹을 확보하기 어렵다면 train only로 먼저 파일을 확인하세요. 결과는 기본적으로 `captures/build/inventory/yolo-*`에 저장됩니다.

기본 장면에서는 작업대의 네 물체를 모두 `test_object`로 분류합니다. 아래 검출 실험에서는 큐브, 원통, 마커 블록에 각각 별도 클래스를 지정했습니다. 빨간 블록이 완전히 가려져도 다른 실험 물체가 보이면 그 물체의 라벨을 남깁니다.

## Model Deployment

모델이 작업대의 머그컵을 찾았을 때, 어떤 사진을 보고 내린 판단인지 확인할 수 있을까요? 추론이 끝날 때까지 카메라는 계속 움직입니다. WorldLab은 검출 결과가 돌아오면 모델이 보았던 RGB 사진을 찾아 그 사진 위에 예측과 정답을 함께 그립니다.

<p align="center">
  <img src="media/deployment.jpg" width="840" alt="실제 YOLO11n 검출 결과를 주황색으로, 동일 프레임의 가시 영역을 하늘색으로 표시한 작업대의 머그컵과 화분">
  <br>
  <sub>한 장면에서 YOLO11n이 컵을 찾았고 정답 박스와의 IoU는 0.994였습니다. 의자로 잘못 판단한 영역도 보입니다.</sub>
</p>

- Build에서 **P**로 모델을 선택합니다. Live에서는 최근 관측을 우선하고 Sync에서는 관측을 하나씩 평가합니다. Game view로 전환하면 작업장을 탐색하면서 오른쪽 작은 화면에서 추론 결과를 볼 수 있습니다.
- **I → 사진 선택 → Run model → Start**로 이미 수집한 사진에서도 같은 검출기를 사용합니다. 출력은 `captures/build/evaluations` 아래에 실행별 JSONL로 남습니다.
- [OpenCV 색상 검출](experiments/detectors.py)과 [사용자 모듈](examples/custom_color.py), [오프라인 평가](examples/evaluate.py)를 제공합니다. 새 모델을 붙일 때는 입력 배열, 전처리와 검출 결과의 좌표, 의미 클래스 매핑을 정의합니다.

## Perception Experiment

**낮은 각도에서 자주 놓치는 물체가 있다면, 사진을 더 찍을 때 카메라를 어디에 두는 게 좋을까요?**

Studio 01에서 큐브와 원통, 마커 블록을 재배치하며 장면을 수집했습니다. 4,200장으로 YOLO11n을 학습한 뒤 작업장에 다시 가져왔습니다. 검증 영상에서 카메라 고도각이 10~17°일 때 보이는 물체 342개 중 18개를 놓쳤습니다. 미리 정한 여섯 구간 중 가장 높은 미검출률이었습니다.

추가로 찍을 수 있는 사진은 800장입니다. 모델 B에는 일반 장면을, 모델 C에는 카메라를 낮춘 장면을 추가했습니다. 두 모델은 같은 초기 가중치에서 출발해 배치 크기 32로 6에폭씩 학습했습니다. 시험용 배치는 수집할 때 따로 떼어 두었습니다.

<p align="center">
  <img src="media/perception.gif" width="840" alt="YOLO11n 모델 C의 6에폭 학습 및 검증 손실 곡선에 이어, Studio 01에서 카메라를 움직이며 세 물체의 검출 결과를 정답과 비교하는 모습">
  <br>
  <sub>모델 C의 실제 학습 로그를 시간 순서로 압축해 재생한 뒤 같은 체크포인트를 Studio 01에 불러온 화면입니다. 주황색 박스는 예측, 청록색 박스는 같은 시점에 보이는 물체의 정답입니다.</sub>
</p>

| 학습 조건 | 전체 mAP50–95 | 전체 재현율 | 저각 재현율 |
|---|---:|---:|---:|
| 기본 4,200장 | 94.67% | 98.85% | 94.84% |
| 일반 800장 추가 | 94.89% | 98.78% | 95.37% |
| 저각 800장 추가 | 95.14% | 98.96% | 96.44% |

표는 두 학습 시드의 평균입니다. 시험 사진 1,050장 중 148장을 저각에서 찍었습니다. 재현율은 신뢰도 0.25, IoU 0.50 기준입니다. 저각에 집중한 모델은 일반 장면을 추가한 모델보다 시드당 물체 2~4개를 더 찾았고, 저각 정밀도는 평균 0.32%p 낮아졌습니다. 같은 작업장의 같은 자산을 다른 위치에서 촬영한 결과입니다. 새로운 자산과 실제 카메라에서의 성능은 아직 모릅니다.

[수집](experiments/collect_e.py) · [통제 조건](experiments/conditions_e.py) · [학습](experiments/train_e.py) · [재배치](experiments/deploy_e.py) · [같은 프레임에서 평가](experiments/eval_e.py)

## Physical Environment

![실제 중력 작업대에서 상자 세 개를 쌓은 뒤 속도와 접촉력을 확인하는 모습](media/physics.jpg)

같은 작업장에 중력을 켜면 어떤 일이 생길까요? 파란 상자를 들어 올리고 회전시킨 다음, 아래 물체에 내려놓아 보세요. 접촉하는 순간에 멈춰서 속도와 접촉력을 읽고, 한 스텝씩 진행하며 카메라 관측이 어떻게 달라지는지 볼 수 있습니다.

`Open-Physics.cmd` 또는 `python physical_mode.py`로 시작합니다. 기존 Build와 Auto Capture는 그대로 유지됩니다.

| 조작 | 키 |
|---|---|
| 물체 선택 · 위치 변경 | Tab · A/D, S/W, Q/E 순서로 X, Y, Z |
| 회전 | X, Y, Z · Shift를 누르면 반대 방향 |
| 질량 · 마찰 | − 또는 = · F로 종류 선택 후 [ 또는 ] |
| 실행과 정지 · 1 ms 진행 · 초기화 | Space · N · R |
| RGB · Depth · Instance ID · 종료 | 1 · 2 · 3 · Esc |

편집은 정지 상태에서만 가능합니다. 변경하면 현재 배치가 속도 0인 새 초기 상태가 되고, R은 최초 장면을 복원합니다. 물성은 실험용 추정값입니다. [Python 예제](examples/physical.py)는 짧게 토크를 가한 뒤 낙하와 적재를 기록하고 같은 입력을 재생해 결과를 대조합니다.

```powershell
& $python -m examples.physical captures/physics
& $python verify_physics.py outputs/rigs
& $python verify_physical_scene.py outputs/scene.json
```

한 작업장에서 낙하부터 정지까지 14개 시점을 비교했습니다. 게임과 렌더 워커의 RGB, FP32 깊이, ID가 모두 일치했습니다. 상자 3개를 쌓은 별도 시험에서는 1 ms 간격으로 계산했을 때 최대 침투가 2.32 mm, 정착 후에는 0.019 mm였습니다. 이 결과는 실제 물체의 마찰이나 로봇 파지 성능을 보장하지 않습니다.

## Robot Grasping

![OMX-F가 두 손가락의 접촉과 마찰로 노란 블록을 들어 올리는 실제 Studio 화면](media/omx.jpg)

블록을 쥔 상태에서 마찰을 줄이면 언제 떨어질까요? [ROBOTIS OMX-F](https://docs.robotis.com/docs/systems/omx/simulation/)를 작업장에 배치하고, 같은 위치 명령을 반복하면서 손가락의 힘과 물체의 움직임을 기록했습니다.

25 g 블록을 약 83 mm 들어 올려 1초간 유지하고 반대편에 내려놓았습니다. 기본 조건의 동일 초기화 5회에서 최종 위치 오차는 0.87 mm였습니다. 마찰을 낮춘 실험에서는 35 mm 올라간 뒤 손에서 빠졌습니다. 모두 가상 환경에서 얻은 결과입니다. 실제 기기의 힘과 모터 응답은 아직 대조하지 않았습니다.

`Open-Robot.cmd` 또는 `python robot_mode.py`로 실행합니다. 처음에는 OMX-F가 선택된 채 정지해 있습니다.

| 조작 | 키 |
|---|---|
| 초기화 후 Pick-and-Place 실행 | P |
| 실행·일시정지 / 제어 한 주기 진행 / 초기화 | Space / N / R |
| 로봇 선택 / 관절 선택 / 목표 각도 변경 | Tab / J / − 또는 = |
| 아래를 향한 TCP 목표를 X, Y, Z로 5 mm씩 이동 | A/D, S/W, Q/E |
| 그리퍼 개폐 / 고정·손목 카메라 전환 | G / C |
| 센서 미리보기 / 종료 | 1·2·3 / Esc |

정지 중에는 명령만 바뀝니다. N 또는 Space를 누르면 물리 상태와 카메라가 갱신됩니다. 자동 경로를 끝내거나 R로 복원하면 수동 조작으로 돌아갑니다.

```powershell
& $python -m examples.robot
& $python -m examples.robot --record captures/omx
```

[SDK 예제](examples/robot.py)에서 관절과 손목을 제어하고 [기록 코드](sdk/robot_episode.py)에서 영상·관절 관측과 시뮬레이터 정답을 구분합니다. 로봇 원본과 변환한 GLB의 라이선스 및 출처는 [OMX-F 고지](assets/omx/NOTICE.txt)와 [Apache 2.0](assets/omx/LICENSE)을 참조하세요.

## Robot Demonstrations

손목 카메라에 블록이 보인 순간, 로봇은 어떤 명령을 받았을까요? Studio의 손목 RGB와 깊이, 물체 ID를 50 ms마다 저장하고, 그 사이 실행한 관절 명령 5개를 함께 기록합니다. 시연을 확정하기 전에 같은 명령을 MuJoCo에서 다시 실행해 접촉과 궤적을 확인합니다.

25 g 블록을 옮긴 기본 시연은 6.95초 동안 관측 140개와 행동 139개를 남겼습니다. 마지막 관측에는 다음 행동이 없습니다. 그리퍼 접점 마찰만 0.08로 낮추면 블록이 69.72 mm 올라갔지만, 최종 수평 오차가 44.39 mm여서 배치에 실패했습니다. 두 기록 모두 원본에 남습니다.

<details>
<summary>시연 수집과 LeRobot v3.0 내보내기</summary>

기존 Godot 실행 설정을 사용합니다. Python 3.11 환경을 수집과 내보내기로 분리합니다.

```powershell
py -3.11 -m venv .tools/p1c
$sim = ".tools/p1c/Scripts/python.exe"
& $sim -m pip install -r requirements-episodes.txt
& $sim demo_episode.py captures/demos --seed 13
& $sim demo_episode.py captures/demos --mode teleop
```

녹화 창에서는 Space로 시작·정지하고 N으로 50 ms를 전진합니다. 관절, TCP와 그리퍼는 위 조작표와 같습니다. **P**는 현재 입력을 한 주기 실행하고 저장합니다. R은 이번 기록을 폐기하고 같은 초기 조건으로 다시 시작합니다. Esc는 저장 없이 종료합니다. C는 화면 시점만 바꾸며 저장 카메라는 `--camera wrist` 또는 `--camera preview`로 선택합니다. 동기 저장 중 실제 시간은 가상 시간보다 느리게 흐를 수 있습니다.

```powershell
& $sim demo_episode.py captures/demos --seed 13 --radius-mm 5 --yaw-rad 0.03 --mass-g 23 27 --pad-mu 0.76 0.84 --table-mu 0.7 0.9 --perturb-mm 5
& $sim demo_episode.py captures/demos --pad-mu 0.08 0.08
& $sim demo_episode.py captures/demos --subscene
& $sim -m pytest tests/test_episodes.py -v
```

기본 [환경](sdk/pick.py)은 20 Hz에서 팔 5축과 그리퍼의 목표 각도를 받아 100 Hz로 보간합니다. `--chunk`는 기존 제어 명령 5개를 직접 적용합니다. `--camera off`는 상태만 기록합니다. 기본 관측은 관절 위치 7개, 속도 7개, 직전 목표 6개입니다. 물체 자세와 목표는 SDK의 `privileged=True`에서만 별도 관측으로 제공됩니다.

아래 예제는 기준 장면과 부분 장면, 교란 후 복구, 저마찰, 명령 묶음, 게임 입력을 실행합니다. 성공한 시연 중 기본 장면과 복구 시연을 선택합니다. 새 출력 폴더를 사용하세요.

```powershell
& $sim verify_episodes.py outputs/p1c
$results = Get-Content outputs/p1c/results.json -Raw | ConvertFrom-Json
$a = Join-Path outputs/p1c $results.base.path
$b = Join-Path outputs/p1c $results.recovery.path
py -3.11 -m venv .tools/lerobot
$lr = ".tools/lerobot/Scripts/python.exe"
& $lr -m pip install -r requirements-lerobot.txt
& $lr export_episodes.py outputs/omx-v3 $a $b
& $lr export_episodes.py outputs/omx-v3 $a $b --verify-only
& $sim -m examples.episodes outputs/omx-v3 $a $b
```

[내보내기](export_episodes.py)는 공식 LeRobotDataset 0.4.4와 PyTorch DataLoader로 전체 샘플을 다시 읽고 경계 패딩을 검사합니다. 동일 카메라의 성공한 20 Hz 시연만 받습니다. 교란을 주기 전 전문가 목표를 학습 라벨로 선택합니다. 실제 실행 명령과 접촉력, 무손실 PNG 깊이(mm) 및 ID는 원본에 유지합니다. [원본 감사](sdk/episodes.py)의 `audit(path)`로 실험을 재생할 수 있습니다. 마지막 예제는 내보낸 목표를 재생합니다. 모델 학습은 수행하지 않습니다.

</details>

## State Behavior Cloning

같은 블록을 다른 곳에 놓아도 로봇이 옮길 수 있을까요? 팔은 항상 같은 곳에서 출발하고, 블록과 목적지는 독립적으로 정했습니다. 작은 범위에서는 전문가 궤적 50개를 평균한 명령만 반복해도 50번 모두 성공했습니다. 반경 편차를 ±20 mm, 방위각 편차를 ±0.15 rad로 키우자 같은 방법의 성공 횟수는 5번으로 줄었습니다.

이 범위에서 [시연 40개](experiments/bc_collect.py)로 학습한 정책을 새로운 배치 30개에 적용했습니다. 블록 자세와 목적지를 포함한 24개 값으로 다음 명령 하나를 예측한 정책은 한 번도 배치에 성공하지 못했습니다. 같은 입력으로 앞으로 1.2초 동안의 명령을 한 번에 예측한 정책은 **23/30**회 성공했습니다. 접근 중 한 번 명령에 교란을 주면 **19/30**회였습니다. 두 정책 모두 시뮬레이터의 물체 상태를 사용합니다.

<details>
<summary>상태 정책 학습과 MuJoCo 평가 재현하기</summary>

위의 두 Python 환경과 새 출력 경로를 사용합니다. 학습에는 PyTorch가 추가로 필요합니다. 실험에는 RTX 3070과 PyTorch 2.7.1+cu128을 사용했습니다. 환경과 배치 평가에는 PyTorch가 필요 없습니다.

```powershell
py -3.11 -m venv .tools/state-bc
$bc = ".tools/state-bc/Scripts/python.exe"
& $bc -m pip install -r requirements-episodes.txt
& $bc -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
$root = "outputs/p1d"
$env:OPENBLAS_NUM_THREADS = "1"
& $sim -m experiments.bc_screen $root
& $sim -m experiments.bc_collect $root
& $lr -m experiments.bc_export $root
& $bc -m experiments.bc_train $root
& $sim -m experiments.bc_eval $root --split val
& $sim -m experiments.bc_hold $root
& $sim -m experiments.bc_eval $root --split test
& $sim -m experiments.bc_diagnose $root
& $sim -m examples.replay_state $root --seed 3000
```

마지막 명령은 Godot에서 [정책을 실행](examples/replay_state.py)하고 매 시점의 명령, 관절 위치, 블록 위치를 로컬 평가 기록과 대조합니다. 환경이 달라지면 수치가 달라질 수 있습니다. 평가 디렉터리는 덮어쓰지 않습니다. 새 모델을 평가할 때는 새 실험 경로를 사용하세요.

[관측 규약](sdk/bc_features.py)은 관절 위치·속도 14개, 물체와 목표를 더한 24개, 직전 명령까지 더한 30개를 구분합니다. [평가 코드](experiments/bc_eval.py)는 시드별 성공 여부와 경로를 함께 저장합니다. 결과는 가상 OMX-F 한 종류와 25 g 블록에 한정됩니다.

수동 시연은 `demo_episode.py captures/demos --mode teleop --teleop-ram-mib 512`로 원본 센서를 메모리에 모아 종료 시 검증·저장할 수 있습니다. 비정상 종료 시 저장 전 프레임은 유실됩니다. 상태 정책의 시연 수집에는 영상과 메모리 버퍼를 사용하지 않습니다.

</details>

### State BC 재계획 실험

정책이 더 자주 관측하면 더 잘 옮길 수 있을까요? 24개 행동을 예측하는 모델 하나로 24, 8, 4, 1개씩 실행한 뒤 다시 계획하는 방법을 비교했습니다. 매 시점에 예측을 갱신하고 같은 실행 시점에 해당하는 과거 예측들을 가중 평균하는 방식도 함께 시험했습니다.

새로운 배치 50개에 학습 초기화 3개를 각각 적용했습니다. 24개 간격으로 학습해 24개씩 실행한 방법이 일반 조건 114/150회, 교란 조건 88/150회로 가장 높았습니다. 매 시점에서 학습하니 전체 시점의 예측 오차는 작아졌지만 같은 24개씩 실행했을 때 배치는 1/150회, 교란 시 4/150회에 그쳤습니다. 짧게 실행할수록 좋아지리라는 예상과 달랐습니다.

검증 결과로 미리 선택한 한 모델은 새 배치에서 일반 32/50회, 교란 17/50회 성공했습니다. 첫 번째 일반 배치를 Godot에서 직접 추론해 명령 139개와 관절·물체 위치를 모두 대조했습니다.

<details>
<summary>재학습, 폐루프 비교, Godot 재배치</summary>

위 실험의 원본과 v3 데이터, 기준 정책 및 평가 기록이 필요합니다. 아래 명령은 기존 실험을 읽고 새 경로에 결과를 남깁니다. 같은 레이아웃과 초기화 번호를 짝지어 비교합니다. 학습용 Python에는 PyTorch, PyArrow, MuJoCo 및 Gymnasium이 필요합니다.

```powershell
$base = "outputs/p1d"
$next = "outputs/p1d2"
$env:OPENBLAS_NUM_THREADS = "1"
& $bc -m experiments.d2_train $base $next
& $sim -m experiments.d2_eval $next --workers 6
& $sim -m experiments.d2_report $next
& $sim -m experiments.d2_offline $base $next
& $sim -m experiments.d2_oracle $base $next
& $sim -m examples.replay_d2 $next
& $sim -m pytest tests/test_d2.py -v
```

[학습 코드](experiments/d2_train.py)는 시연의 마지막 목표를 반복해서 끝부분의 행동도 학습합니다. 교란을 관측하기 전에 미래의 복구 행동을 정답으로 주지 않도록 같은 배치의 일반 시연에서 해당 목표를 가져옵니다. [추론 코드](experiments/d2.py)는 각 시행마다 과거 예측을 비웁니다. [평가 코드](experiments/d2_eval.py)는 검증에서 선택한 모델과 가중치 해시를 고정한 후 새 배치 50개를 평가합니다. [재생 예제](examples/replay_d2.py)는 해당 모델로 직접 추론하고 기록과 대조합니다.

기존 30개 배치의 포화 진단 명령은 `& $sim -m experiments.d2_clip $base "$next/clip.json"`입니다. 이 진단은 당시 P1-D의 동결 모델 및 시험 궤적과 정확히 일치할 때만 실행할 수 있습니다.

</details>

### State BC · 초기 이탈과 복구

![학습한 상태 정책의 실제 시뮬레이션 재배치](media/state-bc.gif)

검증에서 선택한 모델로 새 배치 5100을 실행한 장면입니다. 관절과 물체, 목표의 시뮬레이터 상태를 입력으로 사용했습니다. 이 모델은 시험 50회 중 38회 성공했습니다.

학습 시간을 늘리거나 입력에 작은 노이즈를 주면 로봇이 자기 실수에서 회복할 수 있을까요? 새 배치 50개에 학습 초기화 3개를 적용했습니다. 24개 간격으로 학습하고 24개씩 실행한 기존 모델은 104/150회 블록을 옮겼습니다. 매 시점에서 학습한 모델은 4,000회 업데이트에서 5/150회, 43,438회에서 3/150회 성공했습니다. 긴 학습으로 첫 1초의 경로 오차는 줄었지만 이후 이동이 불안정했습니다.

교란 직후 전문가에게서 제어를 넘겨받는 실험도 했습니다. 복구 시연을 절반 섞으면 200 ms 후 평균 경로 오차가 77.84 mm에서 40.83 mm로 줄었습니다. 일반 조건에서는 23.63 mm에서 37.54 mm로 커졌습니다. 두 정책 모두 교란 뒤 200 ms 시점에 2 mm 이내로 돌아온 사례는 없었습니다.

<details>
<summary>입력 교란, 학습 예산, 전문가 인계 실험 재현</summary>

위 두 실험의 데이터와 동결한 정책·검증 파일을 사용합니다. 검증 30개 배치로 재생 모델을 선택하고, 별도 시험 배치에서 저장한 궤적과 실제 추론을 대조합니다.

```powershell
$last = "outputs/p1d3"
& $sim -m experiments.d3_data $next $last
& $bc -m experiments.d3_train $base $last
& $sim -m experiments.d3_handoff $last 7
& $sim -m experiments.d3_eval $last 7
& $sim -m experiments.d3_report $last
& $sim -m examples.replay_d3 $last --seed 5100
& $bc -m pytest tests/test_d3.py
```

[학습](experiments/d3_train.py) · [정책 인계](experiments/d3_handoff.py) · [검증 및 시험](experiments/d3_eval.py) · [원본 대조](experiments/d3_report.py) · [Godot 재생](examples/replay_d3.py)

</details>

### State ACT와 두 카메라

학습한 로봇이 마지막 동작까지 따라가려면 시연 끝을 어떻게 처리해야 할까요? 40개 시연에서 LeRobot ACT가 에피소드 끝을 넘긴 행동을 손실에서 제외할 때와 마지막 정지 명령을 반복해 학습할 때를 비교했습니다. 24스텝마다 다시 계획하는 조건에서 검증 성공은 59/90회와 78/90회였습니다. 두 방식 모두 같은 30개 배치와 초기화 3개를 사용했습니다.

300개 시연으로 학습한 ACT는 매 50ms마다 새 계획과 이전 계획을 종합해 움직입니다. 기존 시험에서 136/150회(90.7%), 추가 시험에서 139/150회(92.7%) 최종 배치에 성공했습니다. 같은 배치에 기존 MLP를 적용한 결과는 104/150회와 112/150회였습니다. 이 실험에서는 블록과 목표 위치를 시뮬레이터에서 직접 읽었습니다.

다음 실험에서는 블록과 목표 좌표를 정책 입력에서 빼고 **두 카메라 RGB와 관절 위치·속도 14개 값**로 ACT를 학습했습니다. 같은 시연 150개와 초기화 하나로 맞춰 비교했을 때, 시험 50회에서 Vision ACT는 45회, 상태 기반 ACT는 29회 배치에 성공했습니다. 이 한 번의 비교로 어느 입력이 더 우수한지 일반화하기는 어렵습니다. 관측과 추론, 물리 계산에 50ms가 넘게 걸린 주기도 18.6%였습니다.

두 카메라는 한 시뮬레이션 틱을 공유합니다. 손목에 단 카메라와 작업대를 보는 고정 카메라로 목표 링과 블록이 얼마나 보이는지 50개 배치에서 확인했습니다. 고정 카메라에 보이는 링이 14픽셀까지 줄어든 순간에는 손목 카메라에 907픽셀이 남아 있었습니다. 시각 입력 검증은 실제 센서와 DataLoader를 사용했습니다.

### Vision ACT

노란 블록을 들어 녹색 링에 놓는 실험입니다. 로봇은 관절 위치와 속도 14개, 카메라 RGB로 다음 동작을 정합니다. 블록의 위치나 목표 좌표, 깊이, 물체 ID는 정책에 전달하지 않습니다.

<p align="center">
  <img src="media/vision-act.gif" width="640" alt="같은 순간의 손목과 고정 카메라로 본 ACT 정책의 블록 파지, 운반 및 배치">
  <br>
  <sub>왼쪽은 손목, 오른쪽은 고정 카메라입니다. 첫 신규 배치 5300에서 Dual17이 7.8초 만에 배치를 마쳤습니다. 실제 센서 입력을 10 fps로 표시했습니다.</sub>
</p>

**카메라를 하나만 쓴다면 어느 쪽이 유리할까요?** 같은 시연 150개로 관측을 달리해 학습했습니다. 표의 각 열은 초기 가중치가 다른 모델이 같은 신규 배치 50개에 도전한 결과입니다. 성공하려면 블록을 50 mm 이상 들어 1초 유지하고, 목표 반경 15 mm 안에 내려놓은 뒤 400 ms 동안 안정적으로 놓여 있어야 합니다.

| 정책 입력 | 초기화 17 | 29 | 43 | 총 성공 | 초기화 간 표준편차 |
|---|---:|---:|---:|---:|---:|
| 손목 RGB + 관절 | 49 | 50 | 48 | **147/150 (98.0%)** | 1.6%p |
| 손목·고정 RGB + 관절 | 48 | 47 | 48 | 143/150 (95.3%) | 0.9%p |
| 고정 RGB + 관절 | 40 | 40 | 6 | 86/150 (57.3%) | 32.1%p |
| 월드 좌표 GT + 관절 | 33 | 41 | 41 | 115/150 (76.7%) | 7.5%p |
| TCP 로컬 좌표 GT + 관절 | 17 | 50 | 44 | 111/150 (74.0%) | 28.7%p |

손목과 두 카메라가 함께 성공한 경우는 140회였습니다. 손목만 성공한 경우는 7회, 두 카메라만 성공한 경우는 3회입니다. 이 작업대에서는 손목 한 대로도 높은 성공률이 나왔습니다. 고정 카메라를 더했을 때 성능이 높아진다는 증거는 얻지 못했습니다.

**블록 색만 바꿔도 차이가 났습니다.** 같은 두 카메라 모델(초기화 17)을 다시 학습하지 않고 평가했습니다. 노랑은 48/50, 하늘색은 32/50, 회색은 40/50 성공했습니다. 동일한 동작을 재생했을 때 깊이와 ID, 블록 밖 RGB는 같았습니다. 화면에 나타난 하늘색 블록은 노랑보다 약 3% 어두워 색상과 명도의 영향을 완전히 분리할 수는 없습니다.

**20 Hz 제어**에는 매번 50 ms 이내에 관측과 추론, 물리 갱신을 마쳐야 합니다. RTX 3070에서 두 뷰를 한 번에 처리하고 FP32 CUDA Graph로 실행하자 기록 영상 두 편의 평균 추론 시간이 각각 22.04→3.89 ms, 21.24→3.86 ms로 줄었습니다. 기존 시험 50개의 6,988틱에서 명령, 관절 위치와 블록 위치가 모두 일치했습니다. 별도 벽시계 시험에서 1,361틱 중 첫 촬영 포함 212틱, 워커 예열 후 4틱이 마감을 넘겼습니다. 모든 주기에서 20 Hz를 충족하지는 못했습니다.

<details>
<summary>State ACT, 두 뷰 수집 및 관측별 폐루프 재현</summary>

P1-D와 P1-D.3의 데이터·체크포인트 및 평가 결과가 필요합니다. `$act`는 Python 3.11, CUDA 지원 torch 2.7.1, torchvision 0.22.1과 [ACT 의존성](requirements-act.txt)을 갖춘 Python입니다. `$sim`은 기존 MuJoCo 환경, `$lr`은 LeRobot 내보내기 환경입니다. 실행 전에 Godot 경로를 지정합니다.

```powershell
$base = "outputs/p1d"
$prev = "outputs/p1d3"
$run = "outputs/p1e"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
& $sim -m experiments.act_data $prev $run 6
& $act -m experiments.act_train $base $run
& $act -m experiments.act_eval $run $prev --workers 4
& $act -m experiments.act_bench $run
& $sim -m experiments.paired_visibility $run $prev
& $act -m experiments.act_report $run
& $act -m examples.replay_act $run --seed 5200
```

아래 명령은 새 폴더에 무손실 RGB 두 뷰를 담은 소규모 시연을 만들고, 각 이미지가 원본과 일치하는지 다시 읽어 확인합니다.

```powershell
& $sim -m examples.paired_rgb "$run/rgb" --seed 1000 --profile "$run/profile.json"
& $sim -m examples.paired_rgb "$run/rgb" --seed 1001 --profile "$run/profile.json"
$episodes = (Get-ChildItem "$run/rgb/*/episode" -Directory).FullName
& $lr export_episodes.py "$run/paired-v3" @episodes --profile vision
& $lr -m experiments.act_image_check "$run/paired-v3"
```

두 카메라 학습은 앞의 2개를 포함해 150개 시연을 수집합니다. 첫 학습 시 torchvision의 ImageNet ResNet18 가중치가 필요합니다. 평가에서는 저장한 가중치와 실시간 RGB를 사용합니다.

```powershell
& $sim -m experiments.vision_collect $run
& $act -m experiments.vision_act $run
& $act -m experiments.vision_eval $run
```

기존 시험에서 사용한 시드를 분리해 두고, 관측별 비교는 5300~5349에서 수행합니다. 아래 명령은 위의 P1-E 학습과 평가 원본이 필요합니다. 기존 상태 모델 3개와 두 카메라 모델 1개를 재사용합니다. 같은 디렉터리에서는 완료된 평가의 체크섬을 대조합니다. 독립 재실행에는 새 출력 디렉터리를 사용합니다.

```powershell
$study = "outputs/p1e2"
& $act -m experiments.e2_state $run $study
& $act -m experiments.e2_views $run $study
& $act -m experiments.e2_color $run $study
& $act -m experiments.e2_control $run $study
& $act -m experiments.e2_eval $run $study time
& $act -m experiments.e2_eval $run $study pace warm blue gray val test
& $act -m experiments.e2_report $run $study
```

[관측별 학습](experiments/e2_views.py) · [TCP 변환](experiments/e2_state.py) · [제어 및 추론](experiments/e2_control.py) · [폐루프](experiments/e2_eval.py) · [결과 대조](experiments/e2_report.py)

[Vision ACT](experiments/vision_act.py) · [실시간 평가](experiments/vision_eval.py) · [상태 ACT](experiments/act_state.py) · [평가](experiments/act_eval.py) · [멀티뷰 캡처](sdk/paired_camera.py) · [가시성 검증](experiments/paired_visibility.py)

</details>

## OpenUSD and SimReady

노란 블록을 OpenUSD로 옮겨도 그리퍼가 같은 높이에서 블록을 놓칠까요?

[25 g 블록](assets/usd/block/block.usda)을 첫 에셋으로 삼아, 이전과 같은 로봇 명령을 주고 질량·마찰·접근 위치를 바꿔 가며 비교했습니다. **기본 동작 5회와 변형 실험 18회에서 성공 15회, 실패 8회를 그대로 재현했습니다.** 실패한 경우에는 파지, 상승, 유지, 이송, 해제, 정착 중 어느 단계에서 실패했는지도 일치했습니다.

| 실험 조건 | 최고 상승 높이 | 최종 배치 오차 | 결과 |
| --- | ---: | ---: | --- |
| 25 g · 기본 조건 | 83.09 mm | 0.87 mm | 파지와 배치 성공 |
| 25 g · 저마찰 | 35.43 mm | 136.30 mm | 들어 올리다 낙하 |
| 400 g · 같은 그립 토크 | 0.10 mm | 135.84 mm | 하중 지지 실패 |

[빌드 도구](tools/asset_pipeline.py)는 NVIDIA SimReady의 `Robotics-Prop 4.0.0` 필수 규칙과 MuJoCo의 `Core`, `RigidBody` 항목을 검사합니다. 기본 USD에 [MuJoCo 전용 레이어](assets/usd/block/runnables/physics/mujoco.usda)를 선택적으로 결합하고, [실험 설정](scenes/grasp.json)에 따라 블록과 그리퍼·작업 매트 사이의 접촉 조건을 기록합니다. 마찰값은 가상 실험용으로 설정했습니다.

기본 파지 장면은 질량이 균일하게 분포한 직육면체를 사용합니다. 같은 치수로 Godot은 화면에 보이는 상자를, MuJoCo는 여덟 꼭짓점의 볼록 충돌체를 만듭니다. 기본 장면은 저장소에 포함된 [컴파일 결과](assets/usd/block.json)를 사용하므로 **파지 실험만 실행할 때는 USD 도구를 설치할 필요가 없습니다.**

<details>
<summary>USD 원본을 수정하고 파지 실험을 다시 검증하려면</summary>

Windows x64, Python 3.11 환경에서 처음 한 번만 설치합니다. 제작과 검증 도구가 서로 다른 OpenUSD 바이너리를 사용하므로 두 환경은 분리합니다.

~~~powershell
py -3.11 -m venv .venv
.venv/Scripts/python.exe -m pip install -r tools/usd/runtime.lock
foreach ($name in 'author','validation') {
    py -3.11 -m venv ".tools/usd-$name"
    & ".tools/usd-$name/Scripts/python.exe" -m pip install --only-binary=:all: -r "tools/usd/$name.lock"
}
~~~

~~~powershell
.venv/Scripts/python.exe tools/asset_pipeline.py build
.venv/Scripts/python.exe tools/asset_pipeline.py verify
.venv/Scripts/python.exe -m pytest tests/test_usd_block.py -v
~~~

`build`는 검사와 모델 컴파일이 모두 성공한 뒤에만 기존 파일을 교체합니다. `verify`는 같은 원본을 두 번 독립적으로 빌드하고 각 빌드로 23회씩 실험합니다.

- 같은 PC와 버전에서 재빌드한 두 결과는 매 시뮬레이션 단계의 위치·속도 해시로 비교합니다.
- [USD 도입 전 실험](tests/fixtures/p1b_reference.json)과 비교할 때는 최고 상승 높이와 최종 배치 오차가 각각 0.5 mm 이내로 일치하고, 성공 여부와 실패 단계가 같아야 합니다.

원본 로그 두 세트에 약 0.5 GB가 필요합니다. 결과는 콘솔에 출력된 `outputs/usd-…` 폴더에서 확인할 수 있습니다.

</details>

### U자 브래킷의 홈에 손가락이 들어갈까요?

[Open CASCADE로 제작한 STL](assets/as01/bracket.stl)에서 24 mm 홈이 보이더라도 단일 볼록 충돌체는 입구를 막습니다. [OMX-F 손가락을 0.1 mm씩 내리는 검사](tools/as01/jaw.py)에서 단일 외피는 입구에서 접촉했고, 수동 박스 세 개와 CoACD 분할 후 CAD 평면을 복원한 충돌체는 12 mm까지 접촉 없이 진입했습니다. 고정된 부품에서 간섭을 검사하는 실험입니다. 파지해 들어 올리는 단계는 아직 검증하지 않았습니다.

<details>
<summary>AS-01 기준품을 빌드하고 센서와 실제 접촉을 비교하려면</summary>

위의 USD 환경과 Godot 4.8 Forward+를 준비하고 GODOT_EXE에 실행 파일 경로를 지정합니다. 아래 명령은 새 결과 경로를 사용합니다. 형상 도구와 런타임의 Python 환경은 분리됩니다.

~~~powershell
py -3.11 -m venv .tools/as01
.tools/as01/Scripts/python.exe -m pip install --only-binary=:all: -r tools/as01/geometry.lock
$dest = "outputs/as01-$(Get-Date -Format yyyyMMdd-HHmmss)"
foreach ($i in 1..3) {
    .venv/Scripts/python.exe -m tools.as01.build assets/as01/bracket.stl "$dest/build$i" --unit mm --density 1000
    if ($LASTEXITCODE) { throw "AS-01 build failed" }
}
.venv/Scripts/python.exe -m tools.as01.verify "$dest/build1" "$dest/build2" "$dest/build3" "$dest/report"
.venv/Scripts/python.exe -m tools.as01.demo "$dest/build1" "$dest/cavity.mp4"
~~~

[빌드](tools/as01/build.py)는 단일 폐곡면 STL에서 SI 물성을 계산하고 OpenUSD 두 환경과 SimReady에서 확인합니다. [검증](tools/as01/verify.py)은 기준품 치수를 사용해 세 충돌체의 낙하·정착·홈 진입과 Godot RGB·Depth·ID를 검사합니다. 검증 출력은 `report/summary.json`에 남습니다. 선택적인 영상 생성에는 FFmpeg와 Windows Segoe UI 글꼴이 필요합니다.

이 기준품은 1,000 kg/m³ 균일 밀도를 가정했습니다. 자동 분할의 3개 Hull 상한과 축 정렬 평면 복원도 이 실험에 맞춘 설정입니다. 다른 CAD의 충돌 품질은 별도로 검증해야 합니다.

</details>

### 외형이 같으면 움직임도 같을까요?

[같은 외피](assets/as02/revisions.json)에 금속 코어를 넣거나 위치를 옮겨 세 물체를 만들었습니다. Godot의 정면·상단·사선 세 시점에서 초기 RGB, FP32 깊이, 객체 ID의 차이는 모두 **0픽셀**이었습니다. 같은 지점에 같은 충격량을 가하자 150 ms 뒤 움직임이 갈렸습니다.

| 변종 | 질량 | 질량중심 | 충격 후 회전각 | 별도 12° 경사면에서 250 ms 이동 |
|---|---:|---|---:|---:|
| A | 30 g | 중앙 | 19.22° | 0.0036 mm |
| B | 100 g | 중앙 | 11.26° | 0.0033 mm |
| C | 100 g | 편심 | 10.34° | 34.1205 mm |

C의 편심을 유지하고 [접촉 계수](assets/as02/contacts.json)만 B와 같게 바꾸면 이동량은 0.0039 mm로 줄어듭니다. 반대로 B에 C의 접촉 계수를 적용하면 33.9335 mm 움직입니다. 이 결과는 합성 물성으로 진행한 시뮬레이션의 대조 실험입니다.

<details>
<summary>AS-02 다중 밀도 기준품을 빌드하고 결과를 재현하려면</summary>

위 AS-01과 같은 도구 환경에서 실행합니다. 컴파일 후에는 별도의 USD 런타임이 필요하지 않습니다.

~~~powershell
$dest = "outputs/as02-$(Get-Date -Format yyyyMMdd-HHmmss)"
foreach ($i in 1..2) {
    .venv/Scripts/python.exe -m tools.as02.build "$dest/build$i"
    if ($LASTEXITCODE) { throw "AS-02 build failed" }
    $flags = @()
    if ($i -eq 2) { $flags = @("--compare", "$dest/run1") }
    .venv/Scripts/python.exe -m tools.as02.verify "$dest/build$i" "$dest/run$i" @flags
    if ($LASTEXITCODE) { throw "AS-02 verification failed" }
}
~~~

`run1/summary.json`에서 [해석해](tools/as02/reference.py) 대비 오차, 활성 접촉 기록과 센서 비교 결과를 확인할 수 있습니다. 각 실행 폴더의 JSONL은 매 틱의 원본이고 `sensors/`는 PNG와 FP32 NPY입니다. 선택적으로 Matplotlib과 맑은 고딕이 있는 환경에서 `python -m tools.as02.figure "$dest/run1" "$dest/comparison.png"`로 비교 그림을 만듭니다.

</details>

### OMX-F로 브래킷의 한쪽 벽을 잡으면 어떻게 될까요?

<p align="center">
  <img src="media/omx-grasp.gif" width="960" alt="OMX-F가 25g 블록, U자 브래킷의 양쪽 벽, 물성이 다른 세 상자를 잡는 여섯 실험을 같은 시각에 비교한 영상">
  <br>
  <sub>MuJoCo 물리 기록을 Godot에서 0.5배속으로 재생했습니다. Z는 상승량, Fn은 두 패드의 법선력 합입니다.</sub>
</p>

[파지 기준면](assets/grasp_frames.json)을 지정하면 물체 전체 폭 44 mm와 실제 잡는 벽의 폭 10 mm를 구분합니다. 두 벽을 각각 잡은 시뮬레이션에서 약 81 mm 들어 올렸고, 공중에서 손목에 대한 상대 회전은 4.23~4.32°였습니다. 저마찰 100 g 상자는 양쪽 패드가 닿았지만 들리지 않았습니다. [1 ms 접촉 기록](sdk/grasp_balance.py)으로 계산한 상향 지지력 상한은 리프트 구간에서 최대 0.385 N이었고 무게는 0.981 N이었습니다. 각 조건을 한 번씩 실행한 결과입니다.

<details>
<summary>AS-03A 실험과 접촉 모멘트 분해를 재현하려면</summary>

위에서 만든 AS-01 패키지 폴더를 $u, AS-02의 A·B·C 상위 폴더를 $boxes에 지정합니다. 아래 명령은 25 g 블록과 U 양쪽 벽, A/B/C 각각의 4초를 독립 실행합니다.

~~~powershell
$dest = "outputs/as03a-$(Get-Date -Format yyyyMMdd-HHmmss)"
.venv/Scripts/python.exe -m tools.as03.verify $u $boxes "$dest/run"
if ($LASTEXITCODE) { throw "AS-03A verification failed" }
.venv/Scripts/python.exe -m tools.as03.loads "$dest/run" "$dest/loads.json"
# 선택 사항. Godot 4.8, FFmpeg, Windows 맑은 고딕과 Segoe UI, Consolas가 필요합니다.
.venv/Scripts/python.exe -m tools.as03.demo "$dest/run" "$dest/video"
~~~

파이썬 SDK에서 U 벽면을 지정하는 최소 예시입니다. 실제 물체 반력은 접촉 좌표계에서 세계 좌표계로 변환해 기록합니다. GT는 정책 입력에 포함되지 않습니다.

~~~python
import sys
from physics.omx import scene
from sdk.manipulator import Manipulator, trajectory
from sdk.grasp_balance import sample

u = sys.argv[1]  # AS-01 패키지 폴더
cfg = scene(package=u, grasp="positive_wall")
cfg["omx"]["squeeze_rad"] = 0.008
robot = Manipulator(cfg)
for phase, q, grip in trajectory(robot):
    if phase == "transport":
        break
    robot.command(q, grip)
    robot.advance(lambda r: print(r.tick, sample(r, phase)["normal_N"]) if r.tick % 100 == 0 else None)
~~~

여기서 u는 AS-01 패키지 경로입니다. 이 예시는 100 ms마다 출력합니다. 검증 명령은 1 ms마다 전체 데이터를 저장합니다.

</details>

## Embodied AI

카메라가 본 결과로 로봇의 다음 움직임을 정하고, 그 움직임이 다시 카메라 영상에 어떻게 나타나는지 확인하는 실험도 진행했습니다.

<p align="center">
  <img src="media/vision-loop.gif" width="640" alt="오른쪽 위의 고정 카메라로 팔 끝의 자홍색 표식을 관찰하며 두 관절 로봇 팔을 움직이는 실험">
  <br>
  <sub>오른쪽 위는 제어에 사용하는 고정 카메라의 시점입니다.</sub>
</p>

고정 카메라의 RGB 영상에서 로봇 팔 끝의 자홍색 표식을 찾습니다. 제어기는 표식과 화면 속 목표 지점 사이의 오차를 계산해 다음 관절 각도를 조절합니다. 초기 실험에서는 중력이 없는 수평면에서 두 관절 로봇과 색상 기반 제어기를 사용해 이 폐루프를 검증했습니다.

```mermaid
flowchart LR
    A[Observation] --> B["Controller / Policy"]
    B --> C[Action]
    C --> D[MuJoCo Physics]
    D --> E[Godot Sensors]
    E --> A
```

### 실패한 위치에서 다시 수집하기

비교 영상 왼쪽의 Dual 17은 처음 실패를 발견한 모델입니다. 결과표의 기준선 M0는 M1, M2와 조건을 맞추기 위해 같은 학습기로 기존 시연 150개를 처음부터 다시 학습한 모델입니다.

블록의 시작 반경은 기존 영역에서 185~225 mm, 확장 영역에서 150~170 mm입니다. 목표 위치는 기존 범위 안에서 바꿨습니다. 세 정책은 손목·고정 카메라의 RGB와 관절 위치·속도를 입력받았습니다. 정책에는 물체와 목표의 실제 좌표를 전달하지 않았습니다.

| 확장 영역의 진행 단계 | M0 | M1 | M2 |
|---|---:|---:|---:|
| 양쪽 손가락으로 파지 | 16 | 24 | 50 |
| 들어 올려 1초 유지 | 13 | 16 | 50 |
| 목표 반경 15 mm 진입 | 7 | 5 | 49 |
| 놓은 뒤 400 ms 정착 | 1 | 0 | 45 |

기존 영역의 시연을 추가한 M1은 확장 영역에서 M0보다 8번 더 잡았지만 목표 진입은 2번 줄었습니다. M2는 50번 모두 잡았고, 실패한 5번 중 4번도 목표까지는 도달했습니다. 한 번은 오차가 5.35 mm였지만 정착 시간이 381 ms에 그쳐 실패로 기록했습니다.

기존 영역에서는 M0가 성공한 배치 두 개를 M2가 놓쳤습니다. 이번 비교는 학습 초기화 17 하나에서 얻은 결과입니다. 카메라별 역할이나 다른 초기화에서의 성능 차이는 이 실험만으로 구분하기 어렵습니다.

## Lightweight by Design

개인용 GPU 한 장으로도 실험할 수 있도록 간결한 3D 그래픽을 사용하고, 센서와 물리 상태의 일관성을 우선했습니다. 다음은 **RTX 3070 8 GB**에서 측정한 결과입니다.

| Benchmark | Result |
| --- | ---: |
| 1080p 게임 실행 시 Godot 전용 VRAM 최대 표본값 | 635.72 MiB |
| 128×128 RGB 폐루프 | 196.80 steps/s |
| 128×128 RGB-D 폐루프 | 128.05 steps/s |
| 640×480 RGB-D-ID 폐루프 | 49.78 steps/s |
| 마커 중심의 최대 투영 오차 | 0.205377 px |
| 센서 관측과 물리 상태의 시간 차이 | 0 Tick |
| 640×480 RGB-D-ID 자동 수집 · Strict | **33.44장/s** |
| 640×480 RGB-D-ID 자동 수집 · Collection | **40.49장/s** |
| 로컬 전체 회귀 테스트 · 선택 모델 포함 | 259/259 PASS · Gymnasium 경고 3건 |

폐루프 처리량은 두 관절 로봇의 제어 루프를 저장 없이 측정한 값입니다. 별도 YOLO11n 시험에서는 CUDA 320 입력으로 모델 단독 49.37건/s, 뷰파인더 동시 실행 24.81건/s를 측정했습니다. 라이브 모드는 대기 중인 오래된 프레임을 교체합니다.

자동 수집은 GPU 렌더 워커에서 모드별로 5,000장씩 촬영하고 마지막 파일의 저장이 끝날 때까지 측정했습니다. 두 실행 모두 누락 없이 완료했고, 같은 PC에서 재생한 5,000쌍의 세 채널 모두 화소가 일치했습니다.

- **Strict**는 매번 PNG를 다시 디코딩하고 원본과 대조합니다.
- **Collection**은 모든 파일과 메타데이터의 무결성을 검사하고 100개 인덱스마다 한 장을 디코딩합니다. 별도의 전량 사후 검사까지 합치면 **17.79장/s**입니다.

## Research Direction

```mermaid
flowchart LR
    A[Build] --> B[Collect]
    B --> S[Dataset]
    S --> C[Train]
    C --> D[Deploy]
    D --> E[Evaluate]
    E -->|New conditions| A
```

첫 실험에서는 한 작업장에서 같은 물체의 배치와 촬영 조건을 바꿨습니다. 앞으로는 처음 보는 물체나 다른 환경에서도 어떤 데이터가 필요한지 실험하고 싶습니다.

장기적으로는 같은 관측과 행동 구조를 모방학습, 강화학습, Vision-Language-Action 모델 실험으로 확장하고자 합니다. 실제 장비로 검증하기 전에 어떤 조건을 먼저 시험해야 할지 알아볼 수 있는 공간을 만드는 것이 목표입니다.

## Getting Started

Windows 11 x64, Python 3.11, Godot 4.8 stable, Vulkan 환경에서 RTX 3070 8 GB로 실행을 확인했습니다. 작업장 모델과 재질은 저장소에 포함되어 있습니다.

**1.** PowerShell에서 저장소를 내려받고 Python 환경을 준비합니다.

```powershell
git clone https://github.com/donghyun8/WorldLab.git
cd WorldLab
py -3.11 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
```

**2.** [Godot 4.8 stable](https://github.com/godotengine/godot-builds/releases/tag/4.8-stable)의 Windows x64 일반 버전 압축을 풀고, 두 실행 파일을 저장소의 `.tools` 폴더에 넣습니다. 다른 위치에 설치했다면 아래 첫 줄에 콘솔 실행 파일의 전체 경로를 지정하세요.

```powershell
$env:GODOT_EXE = (Resolve-Path '.tools\Godot_v4.8-stable_win64_console.exe').Path
& $python studio.py
```

### Studio 01

Windows에서는 [Open-WorldLab.cmd](Open-WorldLab.cmd)를 더블 클릭하면 자유 탐험으로 시작합니다. **F1 또는 Esc**로 작업 공간 메뉴를 열고 카드를 클릭하거나 숫자 키를 누르세요. 작업대와 로봇을 가까이에서 바라볼 때는 화면에 나타나는 **F**로 바로 이동할 수 있습니다.

| 키 | 공간 | 첫 조작 |
|---|---|---|
| 1 | 자유 탐험 | WASD 이동, 마우스 시선, Q/E 높이 |
| 2 | 물체 배치 | 물체를 드래그하거나 R로 회전, B로 탐험 전환 |
| 3 | 센서 카메라 | 1·2·3으로 RGB·깊이·ID 확인, 왼쪽 클릭 촬영, C로 복귀 |
| 4·5·6 | 자동 수집 · 데이터셋 · 물체 검출 | 패널을 사용하고 Esc로 닫기 |
| 7 | 중력 실험 | 실행 버튼으로 낙하와 접촉 확인 |
| 8 | 로봇 조작 | 블록과 링 배치, 수동 조작, 자동 파지, ACT · BC 모델 실행 |

**두 번 수집하고 게임에서 ACT 불러오기**

Windows에서 CUDA용 ACT 환경과 ResNet18 사전 학습 가중치가 준비되어 있으면 로봇 조작 화면 오른쪽 **GPU 작업**에서 실행할 수 있습니다.

1. **2회 수집**을 누르면 별도 작업자가 시드 1000과 1001에서 손목·고정 카메라 RGB와 전문가 행동을 저장합니다. 직접 옮긴 물체 위치는 게임에서 모델을 비교할 때 쓰며 이 수집에는 고정 시드를 사용합니다.
2. **ACT 40회**를 누르면 최근 확정된 두 시연으로 40번 업데이트합니다. 검증을 통과한 패키지는 **검증용 ACT**에 등록되고 같은 초기 배치에 열립니다. **N**으로 한 단계 실행할 수 있습니다. 이 모델로 작업 성공률을 평가하지 않습니다.
3. **작업 취소**를 누르면 부분 출력은 작업 폴더에 격리됩니다. 기존 모델과 배치를 다시 열고 처음부터 일시정지합니다. 작업 중에는 보조 렌더러와 정책을 해제하고 화면을 15 FPS로 제한합니다.

기본 저장 위치는 `workspace/jobs`, `workspace/datasets`, `workspace/models`입니다. [작업 관리자](sdk/jobs.py)와 [수집·학습 작업자](tools/studio_worker.py)는 이 두 작업만 지원합니다.

**실패한 위치 주변에 시연 추가하기 · 실험 기능**

로컬 Dual 17 패키지 v1.1.0과 P1-E 원본 시연 150개가 필요합니다. 고정 카메라에서 목표 링을 기존 영역 안에 두고 블록만 점선 밖으로 옮깁니다. 작업대 원점에서 블록까지 거리가 약 160 mm인 배치가 한 예입니다.

1. **Space**로 실행합니다. 실패하면 오른쪽 카드에서 파지, 유지, 목표 진입 중 어느 단계까지 진행됐는지 확인합니다.
2. **주변 보강 수집**을 누릅니다. 처음 실패한 위치에 표시되는 부채꼴의 반경 폭과 각도 폭을 슬라이더로 조절합니다. **R**로 돌아갈 수 있습니다.
3. **50회 보강 + 대조 50회 → 재학습**은 장시간 GPU 작업입니다. 10개 시드로 먼저 검사하고, 조건을 통과하면 실제 시연 100개를 추가 수집합니다. 같은 초기화에서 기준·일반 추가·보강 모델을 각각 처음부터 학습하고, 각 모델을 기존 및 확장 영역에서 각각 50회 평가합니다. 도중에 취소하면 작업 폴더에 격리됩니다.

실험 결과의 기본 경로는 `workspace/experiments/<job_id>`입니다. 데이터 목록은 기존 시연을 해시로 참조합니다. 원본 시연은 보존해 주세요. 완료 후 **보강 실험 → M2**를 불러오면 기존·확장 영역의 평가 결과가 표시됩니다. 시연과 가중치는 로컬에 저장됩니다.

**같은 배치에서 모델 비교하기**

1. 로봇 조작에서 노란 블록과 초록 목표 링을 마우스로 드래그합니다. 민트색은 이동 후보 영역입니다. 노란색과 초록색 점선은 불러온 모델이 선언한 블록과 목표의 학습 영역입니다. 점선 밖도 실험할 수 있습니다. 두 대상이 겹치거나 이동 영역을 벗어나면 원래 위치를 유지합니다. 드래그 중 오른쪽 클릭으로 취소할 수 있습니다.
2. 왼쪽에서 모델 종류와 체크포인트를 선택하고 **모델 불러오기**를 누릅니다. 예를 들어 Vision ACT의 ‘두 카메라 · 17’을 선택하면 손목과 고정 카메라 RGB를 함께 사용합니다. State ACT와 일부 BC는 시뮬레이터의 물체·목표 정보를 사용하며 화면에 표시됩니다.
3. **Space**로 실행과 일시정지, **N**으로 한 단계, **C** 또는 우측 상단 영상 클릭으로 메인과 보조 시점을 맞바꿉니다. **M**은 메인, **V**는 보조만 고정·손목 사이에서 바꿉니다. **1 / 2 / 3**은 보조의 RGB·깊이·ID입니다. 일시정지 중에도 바로 전환됩니다. **R**은 같은 초기 배치로 돌아갑니다. 모델을 교체하거나 **수동 조작**으로 돌아가도 이 배치가 유지됩니다. **P**는 수동 모드에서 자동 파지, 모델 모드에서 다음 배치입니다.

Studio 01은 전체 화면으로 열립니다. 기본은 메인 고정 시점과 보조 손목 시점입니다. 물체 편집은 메인 고정 시점에서 가능합니다. 실행 중인 물체를 옮기려면 먼저 **R**을 누르세요. 블록 방향은 로봇의 접근 방향에 맞춰 자동으로 바뀝니다. 이동 허용 여부와 파지 성공 여부는 별개입니다. 직접 편집한 배치는 현재 세션에서 유지됩니다.

탐험과 배치, 센서 및 데이터 도구가 같은 작업대를 사용합니다. 중력과 로봇 실험은 각자의 물리 장면을 유지하며 나가면 일시정지됩니다. 모델 목록은 로컬 P1-D부터 P1-E.2까지의 실험 산출물과 설치 환경에 따라 달라집니다. Vision ACT에는 CUDA, [ACT 환경](requirements-act.txt)과 해당 가중치·메타데이터가 필요합니다. 공개 저장소에는 가중치가 포함되지 않습니다. `Open-Build.cmd` 등 기존 독립 실행 방법도 유지합니다.

**패키지 ACT**는 로봇 조작의 모델 목록에서 선택할 수 있습니다. 로컬 P1-E 및 P1-E.2 산출물이 있는 경우 아래 명령으로 Dual 17, Wrist 17, State Hold150 17을 등록합니다. 이미 변환한 패키지를 사용하는 PC에는 기존 학습 데이터나 원본 체크포인트가 필요하지 않습니다. 실행할 때 [ACT 환경](requirements-act.txt)과 기존 WorldLab 로봇 자산은 필요합니다.

```powershell
# $act는 ACT 환경의 Python 실행 파일입니다.
& $act -m tools.migrate_act --domain
& $act -c "from sdk.policy_package import Registry; r=Registry(); print(list(r.scan()), r.errors)"
```

게임 시작 전에 패키지 폴더를 `workspace/models/<id>/<version>/`에 넣으세요. 작업 공간은 환경 변수 `WORLDLAB_WORKSPACE`로 바꿀 수 있습니다. F1 → 8 → 패키지 ACT → 모델 선택 → 모델 불러오기 → Space 순서로 실행합니다. 직접 배치한 블록과 목표는 모델을 바꿔도 그대로 유지됩니다.

**초기 배치 인스펙터**에서 Dual 또는 Wrist 17 v1.1.0을 불러오면 오른쪽 패널이 드래그를 따라 갱신됩니다. 블록과 목표의 거리는 같은 영역의 경계까지 벗어난 거리입니다. 최근접 시연은 두 XY 좌표를 함께 비교해 가장 가까운 시연 하나의 거리와 시드를 보여 줍니다. 위치가 영역 안에 있어도 질량, 접촉쌍 마찰, 색상, 조명이 다르면 차이가 표시됩니다. 마우스를 놓으면 별도 물리 상태에서 스크립트 전체의 관절 한계와 충돌을 확인합니다. 접근 가능한 배치에서도 정책이 실패할 수 있습니다.

`--domain`은 기존 v1.0.0을 보존하고 v1.1.0을 등록합니다. 옵션 없이 변환하면 기존 v1.0.0 형식을 사용합니다. 시연 좌표가 없으면 최근접 거리는 Unknown입니다. State Hold150과 기존 실험 체크포인트처럼 학습 영역 정보가 없으면 점선도 표시하지 않습니다.

<details>
<summary>Model Package 스키마 1.0과 선택적 시연 좌표 파일</summary>

[패키지 스키마 및 Registry](sdk/policy_package.py) · [마이그레이션](tools/migrate_act.py) · [실행 어댑터](sdk/act_adapter.py) · [수치 검증](experiments/a1_verify.py)

| 파일 | 의미 |
|---|---|
| `policy.json` | 스키마 1.0, 폴더명과 일치하는 ID·버전, 내장 어댑터 `worldlab.lerobot_act`, 모델 종류와 고정 상대 경로 |
| `contract.json` | 모델별 실행 조건. 센서와 관절 순서, GT 사용 여부, 물리 및 제어 주기, 24단계 청크와 TE 0.01 |
| `weights/model.safetensors` | 개별 텐서의 dtype과 형상을 보존한 모델 파라미터 및 버퍼 |
| `config/normalization.json` | 관측·행동 통계, 저분산 축, 상수 축 잠금, Vision의 카메라 순서와 RGB 정규화 |
| `training_envelope.json` | 기준 좌표계와 블록·목표 조건을 함께 기록한 영역 목록. 불명인 경우 `unknown`과 빈 목록 |
| `provenance.json` | 원본 체크포인트와 메타데이터 해시, 시드, 확인 가능한 원본 시연 매니페스트 해시. State Hold150은 `partial` |
| `environment.lock` | 패키징 환경의 버전 기록. 다른 환경에서 실행할 때는 contract의 필수 런타임을 검사 |
| `config/coverage.json` | 선택 사항. 시연별 초기 블록·목표 XY 좌표, 영역 및 시드 |
| `checksums.json` | 자신을 제외한 7개 또는 8개 파일의 상대 경로별 SHA-256 |

파일은 UTF-8 JSON, 정렬된 키, 공백 없는 구분자와 마지막 LF를 사용합니다. 파일명은 패키지 내부 POSIX 상대 경로만 허용합니다. 절대 경로, 링크, 미등록 파일, 외부 어댑터 코드는 거부합니다. 체크섬은 무결성을 확인하며 배포자의 신원은 보증하지 않습니다. 같은 ID와 버전은 덮어쓰지 않습니다. 고정된 환경 스냅샷으로 재패키징하려면 `--lock <기존 environment.lock> --workspace <새 작업 공간>`을 지정합니다.

</details>

**F8**로 음악을 켜거나 끌 수 있습니다. 메뉴에서 조절한 음량과 음소거 상태는 다음 실행에도 유지됩니다. 배경 음악 [Quiet Circuit](godot/quiet_circuit.ogg)은 외부 음원과 샘플 없이 직접 합성한 96초 루프이며, 이 음원은 [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)으로 제공합니다. 게임 창은 VSync를 끄고 최대 144 fps로 실행합니다. 실제 표시 빈도는 모니터 설정에 따라 달라집니다. 통합 게임의 백그라운드 센서 워커는 최대 60 fps로 제한합니다. 연구용 독립 렌더 워커의 프레임 제한은 변경하지 않았습니다.

### Optional model setup

아래 명령은 프로젝트 루트에서 실행합니다. 게임 기본 환경과 별도로 준비합니다. OpenCV 예제는 체크포인트 없이 실행할 수 있습니다.

```powershell
py -3.11 -m venv .tools/deploy
$deploy = '.\.tools\deploy\Scripts\python.exe'
& $deploy -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
& $deploy -m pip install -r requirements-deploy.txt
.\Open-Deploy.cmd
```

NVIDIA GPU에서 검증한 예시입니다. CPU 전용 환경은 PyTorch 주소의 cu128을 cpu로 바꾸세요. [YOLO11n 검출 가중치](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt)를 별도로 받아 `.tools/weights/yolo11n.pt`에 두면 yolo 기본 설정을 사용할 수 있습니다. 신뢰할 수 있는 로컬 파일만 사용하세요. 사용자 체크포인트의 의미 클래스는 같은 이름의 `.classes.json`으로 지정합니다. 예를 들어 `custom.pt`에 대응하는 `custom.classes.json`의 내용은 `{"0":"test_object","1":"mug"}`입니다.

```powershell
& $deploy -m examples.model_live captures/live --adapter yolo --device cuda --size 640
& $deploy -m examples.evaluate captures/demo.sqlite captures/first.jsonl --adapter examples.custom_color:BlueDetector --path examples/blue.json
```

세 가지 실험 클래스로 실행할 때는 아래 명령으로 Studio를 열고, P 패널에서 yolo와 학습한 체크포인트를 선택합니다. 일반 게임에서는 기존 물체 분류를 유지합니다. 정량 비교를 재현할 때는 신뢰도 0.25와 Sync를 선택합니다.

```powershell
& $deploy -m experiments.collect_e captures/experiment play
```

### Controls

| 조작 | 동작 |
| --- | --- |
| 왼쪽 클릭 · 드래그 | 물체 선택 · 수평 이동 |
| `Tab` 또는 오른쪽 목록 | 가려진 물체까지 선택 |
| `M` / `R` | 이동 / 회전, 세계 좌표계의 X·Y·Z축 기준 |
| `Fine` | 한 번에 1 mm 또는 1°씩 조절 |
| `Z spin` / `Stop spin` | 세워 둔 물체의 회전 속도 조절 / 정지 |
| `On mat` / `Reset object` | 매트에 내려놓기 / 선택한 물체만 초기화 |
| `WASD` · `Q` / `E` | 이동 · 하강 / 상승 |
| 편집 중 우클릭 드래그 · `F` | 시선 변경 · 작업대 시점 복귀 |
| `G` | 작업대 배치를 고정하고 Auto Capture 열기 |
| `I` | Build에서 Dataset Inventory 열기 |
| `P` | Build에서 Model Deployment 열기 · 선택 설치 필요 |
| `B` / `C` | 배치 편집과 탐색 전환 / 센서 화면 전환 |
| `F5` / `F9` | 배치 한 개를 덮어쓰기 / 불러오기 |
| 센서 화면에서 왼쪽 클릭 | 현재 시점의 RGB·깊이·ID 저장 |
| `Esc` | 종료 |

배치는 `captures/build/layout-01.json`에 저장됩니다. 다른 실험을 따로 보관하려면 실행할 때 `--out captures/experiment-02`처럼 폴더를 지정하세요.

수동 촬영 결과는 `captures/build/photos/`에 저장됩니다. 로봇 영상 제어 실험은 같은 PowerShell에서 `& $python spike_e.py --game --steps 500`으로 실행합니다.

### First Experiment

빨간 블록을 선택한 뒤 `G`를 누르고 Mode를 `condition`, Condition variable을 `sun`으로 맞춰 보세요. Sun energy에 `0.25,5`, Frames에 `10`을 입력하고 Sampling을 `uniform`으로 두면 같은 구도에서 조명 세기만 열 단계로 바뀝니다. **Preview**로 구도를 확인한 뒤 **Start**를 누릅니다.

게임의 자동 촬영 결과는 기본적으로 `captures/build/collections/`에 저장됩니다. 데이터를 따로 보관하려면 Destination을 바꾸세요.

### Python SDK

[시점 변경](examples/orbit.json) · [장면 변화](examples/scene.json) · [조명 변화](examples/condition.json) · [실행 예제](examples/collect.py)

```powershell
& $python -m examples.collect examples/orbit.json --preview
& $python -m examples.collect examples/scene.json
# F5로 저장한 작업대를 사용하려면
& $python -m examples.collect examples/condition.json --layout captures/build/layout-01.json
```

```python
from sdk.capture import Collection, Plan, audit, replay, visible

plan = Plan(name="cube", target="sample_13", count=12, sampling="random", seed=725)
job = Collection(plan, output="captures/collections")
result = job.run()
print(result["state"], result["committed"], job.root)
print(audit(job.root))  # 전체 파일과 디코딩한 화소 검사
if result["committed"]:
    first = min(p for p in (job.root / "frames").iterdir() if p.name.isdecimal())
    print(visible(first)["sample_13"])
# replay(job.root, "captures/repeated").run()  # 같은 배치와 난수 조건으로 새로 촬영
```

설정과 기준 배치는 `collection.json`, 확정된 각 사진은 `frames/<번호>/`, 실행 결과는 `result.json`에 있습니다. 비정상 종료 후 **기존 생산 프로세스가 끝난 상태에서만** `python -m examples.collect <수집폴더> --recover`를 실행하세요. 미완료·손상 파일을 격리하고 누락 번호를 기록합니다. 재실행은 새 폴더를 만듭니다.

### Dataset API

[세 배치 촬영](examples/inventory_samples.py) · [검색 및 YOLO 내보내기](examples/inventory.py) · [선택 사항인 PyTorch DataLoader](examples/torch_inventory.py)

```powershell
& $python -m examples.inventory_samples captures/demo
& $python -m examples.inventory captures/demo captures/demo.sqlite captures/yolo-demo
```

첫 번째 명령으로 세 배치를 각각 9장씩 촬영합니다. 두 번째 명령은 파일을 검사하고 SQLite 인덱스를 만든 뒤 컬렉션을 분할합니다. 기존 내보내기 폴더는 덮어쓰지 않습니다. 게임에서는 Library folder에 `captures/demo`를 입력하고 Scan을 누르세요.

```python
from dataset import Inventory

inv = Inventory("captures/demo.sqlite")
print(inv.statistics())
for row in inv.search(mode="scene", distance=(0.7, 1.1), limit=3):
    item = inv.load(row["fid"])
    print(item["objects"][row["target"]], item["K"], item["T_optical_from_world"])
train = inv.dataset(split="train")
print(train[0]["rgb"].shape, train[0]["depth_m"].dtype)
```

파일을 옮기거나 변경했다면 `inv.rebuild("captures/demo")`로 재검사합니다. 분할 설정과 멤버십은 DB 옆의 `.split.json`에도 기록합니다. 동일한 데이터에서만 복구하며, 내용이 달라졌다면 `inv.errors()`를 확인한 후 새 분할을 지정하세요. 5,027장의 실제 촬영본으로 두 차례 재구축과 YOLO 내보내기를 검증했습니다. 학습 도구로는 Ultralytics의 데이터 로더까지 실행했습니다.

<details>
<summary>선택 실험 · DOFBOT Pro 모델 가져오기</summary>

DOFBOT Pro 원본과 변환 메시를 별도로 준비하는 실험입니다. 사용 권한이 있는 `DOFBOT_Pro_V24` 구조의 USD가 있으면 아래 변환기로 메시와 로봇 정의를 생성할 수 있습니다. 소스 경로는 실제 파일 위치에 맞춰 주세요.

```powershell
& $python -m pip install usd-core==26.11 fast-simplification==0.2.0
& $python -m assets.dofbot_usd .\dofbot_pro.usd
& $python dofbot.py
```

</details>

### Repository Structure

| 경로 | 역할 |
| --- | --- |
| [scenes](scenes) · [assets](assets) | 작업장 배치, 물체 정의와 모델 제작 |
| [physics](physics) · [core](core) | MuJoCo 물리 상태, 좌표 변환과 엔진 간 통신 |
| [godot](godot) | 작업장과 센서 렌더링, 편집 화면 |
| [sdk](sdk) · [examples](examples) | 게임과 Python에서 공유하는 자동 촬영 설정과 실행 |
| [experiments](experiments) | 검출 어댑터, 사용자 알고리즘, 수집·학습·재배치·비교 실험 |
| [dataset](dataset) | SQLite 카탈로그, 조건 검색, 통계, 그룹 분할과 YOLO 검증 |
| [sensors](sensors) | 카메라 보정값, 촬영 데이터와 로봇 동작 기록 |
| [tests](tests) | 좌표·투영·시간 일치, 저장과 복원, 실제 엔진 통합 시험 |

```powershell
& $python -m pytest -q tests/test_build.py tests/test_capture.py tests/test_inventory.py
& $python -m pytest -q
```

**AS-03A 검증** · 기존 회귀 372개와 신규 테스트 16개가 모두 통과했습니다. 25g 블록의 기존 실험 23회에서 변경 전후 196,490틱의 운동·접촉 기록이 일치했습니다.

**Phase B 검증** · Windows와 RTX 3070 8GB에서 아래 선택 시험과 로컬 에셋을 포함해 355개가 모두 통과했습니다. 건너뛴 시험은 없었고 Gymnasium이 행동 공간 정규화와 관측 범위에 관한 경고 3건을 출력했습니다.

전체 시험은 Godot 창을 여러 번 엽니다. USD 추가 시험 20개 중 실제 빌드를 실행하는 5개에는 위의 USD 도구가 필요합니다. 시연 관련 12개는 gymnasium 1.2.3과 pyarrow 21.0.0을 설치한 환경에서 실행합니다. P0-D의 실데이터 시험은 위 세 배치 예제로 만든 DB의 절대 경로를 `WORLDLAB_DB`에 설정합니다. CUDA 및 YOLO11n 체크포인트가 준비되어 있다면 `WORLDLAB_CUDA=1`을 설정하고 모델 환경의 Python으로 pytest를 실행합니다. 공개 저장소에는 별도 DOFBOT Pro 모델을 포함하지 않았습니다. DOFBOT Pro 모델을 준비하지 않은 경우 해당 실험 두 개는 건너뜁니다.

로컬에서 전체 실험을 재검사하려면 원본 시연, 모델 패키지와 완료한 작업이 필요합니다. `WORLDLAB_A3_SMOKE=1`은 실제 수집·학습·취소를, `WORLDLAB_B_SMOKE=1`은 소규모 보강 학습 및 편집 화면을 검사합니다. `WORLDLAB_B_DEMO`에 완료한 보강 실험 ID를 지정하면 ffmpeg로 같은 실패 배치의 전후 영상을 다시 만듭니다. **시험 전에 `WORLDLAB_TEST_OUTPUT`을 새 결과 폴더로 지정**하면 이전 녹화본을 보존하고 검증용 모델도 임시 작업공간에 등록합니다.
