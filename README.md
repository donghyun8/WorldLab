<h1 align="center">WorldLab</h1>

<p align="center"><strong>A Playable World for Embodied AI</strong></p>

<p align="center">게임처럼 세계를 구성하고, 탐험하고, 데이터를 수집하며 AI와 로봇을 실험하는 가상 연구 환경</p>

<p align="center">
  <a href="#motivation">Motivation</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#auto-capture">Auto Capture</a> ·
  <a href="#embodied-ai">Embodied AI</a> ·
  <a href="#getting-started">Getting Started</a>
</p>

<p align="center">
  <img src="media/worldlab.gif" width="800" alt="작업장을 지나 빨간 블록을 옮기고 기울인 뒤 카메라에서 RGB, 깊이, 물체별 마스크를 차례로 확인하는 모습">
  <br>
  <sub>Studio 01에서 작업대로 이동해 블록을 배치하고 센서 화면을 확인하는 과정입니다. 실제 실행 화면을 편집했습니다.</sub>
</p>

## Motivation

Computer Vision과 Robotics를 공부하면서 다양한 알고리즘을 직접 구현하고 검증할 수 있는 환경이 필요하다고 느꼈습니다.

예를 들어 물체 검출 모델이 빨간 블록을 놓쳤을 때, 카메라의 위치 때문인지, 조명이 달라져서인지, 앞에 놓인 물체에 가려져서인지 궁금해집니다. 원인을 확인하려면 같은 장면으로 돌아가 한 가지 조건만 바꿔 가며 다시 촬영해야 합니다. 이때 블록이 실제로 얼마나 보였는지 비교할 수 있는 기준 데이터(Ground Truth)도 필요합니다.

현실에서 이런 실험을 반복하려면 센서와 로봇을 준비하고, 물체의 자세와 카메라 구도를 매번 재현해야 합니다. 가상 공간에서 물체의 3차원 구조, 카메라의 투영 관계, 좌표계와 물리적 움직임을 일관되게 유지할 수 있다면 그중 많은 문제를 직접 실험해 볼 수 있습니다.

**그런 세계를 게임처럼 자유롭게 구성하고 활용할 수 있다면 어떨까?**

WorldLab은 이 질문에서 시작했습니다.

## A Playable Research Environment

작업장을 돌아다니다가 실험하고 싶은 물체를 발견하면 직접 옮기고 돌려 봅니다. 카메라를 눈높이에서 작업대 가까이로 낮춰 보고, 원하는 구도를 잡으면 물체의 배치와 카메라 시점을 함께 저장합니다. 같은 장면을 다시 불러와 다른 조건으로 촬영할 수도 있습니다.

게임처럼 조작할 수 있게 만든 이유는 실험을 떠올린 순간부터 첫 데이터를 얻기까지의 과정을 짧게 만들고 싶었기 때문입니다. 지금은 **Studio 01의 네 물체를 직접 배치하고, 게임과 Python에서 같은 방식으로 센서 데이터를 수집**할 수 있습니다.

## Architecture

WorldLab은 물리 시뮬레이션을 담당하는 **MuJoCo**와 실시간 3D 게임 엔진인 **Godot**를 Python으로 연결합니다.

```mermaid
flowchart LR
    S["Scene Manifest"] --> M["MuJoCo"]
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

게임과 [Python SDK](sdk/capture.py)는 같은 수집 코드를 사용합니다. 기준 배치, 시드, 샘플 순서, 실제 적용된 값과 거부 사유를 기록해 같은 조건을 다시 구성할 수 있습니다. 현재 작업대는 무중력 환경이며 각 촬영 시점에 물체를 독립적으로 재배치합니다.

## Embodied AI

카메라가 본 결과로 로봇의 다음 움직임을 정하고, 그 움직임이 다시 카메라 영상에 어떻게 나타나는지 확인하는 실험도 진행했습니다.

<p align="center">
  <img src="media/vision-loop.gif" width="640" alt="오른쪽 위의 고정 카메라로 팔 끝의 자홍색 표식을 관찰하며 두 관절 로봇 팔을 움직이는 실험">
  <br>
  <sub>오른쪽 위는 제어에 사용하는 고정 카메라의 시점입니다.</sub>
</p>

고정 카메라의 RGB 영상에서 로봇 팔 끝의 자홍색 표식을 찾습니다. 제어기는 표식과 화면 속 목표 지점 사이의 오차를 계산해 다음 관절 각도를 조절합니다. 현재는 중력이 없는 수평면에서 두 관절 로봇과 색상 기반 제어기를 사용해 이 폐루프를 검증했습니다.

```mermaid
flowchart LR
    A[Observation] --> B["Controller / Policy"]
    B --> C[Action]
    C --> D[MuJoCo Physics]
    D --> E[Godot Sensors]
    E --> A
```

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
| 로컬 전체 회귀 테스트 · 선택 모델 포함 | 114/114 PASS |

폐루프 처리량은 두 관절 로봇의 제어 루프를 저장 없이 측정한 값입니다. 학습된 AI 모델의 추론 속도는 아직 측정하지 않았습니다.

자동 수집은 GPU 렌더 워커에서 모드별로 5,000장씩 촬영하고 마지막 파일의 저장이 끝날 때까지 측정했습니다. 두 실행 모두 누락 없이 완료했고, 같은 PC에서 재생한 5,000쌍의 세 채널 모두 화소가 일치했습니다.

- **Strict**는 매번 PNG를 다시 디코딩하고 원본과 대조합니다.
- **Collection**은 모든 파일과 메타데이터의 무결성을 검사하고 100개 인덱스마다 한 장을 디코딩합니다. 별도의 전량 사후 검사까지 합치면 **17.79장/s**입니다.

## Research Direction

```mermaid
flowchart LR
    A[Build] --> B[Collect]
    B --> C[Train]
    C --> D[Deploy]
    D --> E[Evaluate]
    E -->|New conditions| A
```

현재는 **Build와 Collect**를 연결했습니다. 다음 목표는 직접 모은 데이터로 물체 검출 모델을 학습하고 같은 작업장에 다시 배치해, 예측과 Ground Truth를 비교하는 것입니다. 모델이 가려진 물체를 자주 놓친다면 해당 조건의 사진을 더 수집하고 재학습 효과를 확인할 수 있습니다.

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
& $python build_mode.py
```

Python이 물리 시뮬레이션을 시작하고 Godot 창을 엽니다. 위 폴더 구성이라면 다음부터는 `Open-Build.cmd`를 더블 클릭해도 됩니다.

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
| [sensors](sensors) | 카메라 보정값, 촬영 데이터와 로봇 동작 기록 |
| [tests](tests) | 좌표·투영·시간 일치, 저장과 복원, 실제 엔진 통합 시험 |

```powershell
& $python -m pytest -q tests/test_build.py tests/test_capture.py
& $python -m pytest -q
```

전체 시험은 Godot 창을 여러 번 엽니다. 공개 저장소에는 별도 DOFBOT Pro 모델을 포함하지 않았습니다. DOFBOT Pro 모델을 준비하지 않은 경우 해당 실험 두 개는 건너뜁니다.
