<h1 align="center">WorldLab</h1>

<p align="center"><strong>직접 꾸민 가상 작업장에서 카메라와 로봇을 실험하는 환경</strong></p>

카메라를 조금 낮추면 빨간 블록이 원기둥에 얼마나 가릴까요? 같은 자리에서 블록을 돌려도 카메라가 보고 있는 물체를 구분할 수 있을까요?

WorldLab에서는 작업장을 돌아다니며 물체를 옮기고, 원하는 구도를 잡아 사진을 찍습니다. 셔터를 한 번 누르면 **카메라에 보인 색과 깊이, 각 픽셀이 어느 물체에 속하는지**가 함께 기록됩니다. 마음에 드는 배치는 카메라 위치까지 저장해 두었다가 다시 불러올 수 있습니다.

<p align="center">
  <a href="#작업대에서-해보기">작업대에서 해보기</a> ·
  <a href="#빠른-시작">빠른 시작</a> ·
  <a href="#한-장에-담기는-정보">한 장에 담기는 정보</a> ·
  <a href="#카메라로-로봇-움직이기">로봇 실험</a>
</p>

<p align="center">
  <img src="media/worldlab.gif" width="800" alt="작업장을 지나 빨간 블록을 옮기고 기울인 뒤 카메라에서 RGB, 깊이, 물체별 마스크를 차례로 확인하는 모습">
  <br>
  <sub>Studio 01에서 작업대로 이동해 블록을 배치하고 센서 화면을 확인하는 과정입니다. 실제 실행 화면을 편집했습니다.</sub>
</p>

## 작업대에서 해보기

처음 실행하면 작업대 위에 네 개의 물체가 놓여 있습니다. **빨간 블록을 원기둥 뒤로 옮겨서, 가려지는 정도에 따라 사진이 어떻게 달라지는지** 살펴보세요.

1. 빨간 블록을 왼쪽 버튼으로 끌어 옮깁니다. 오른쪽 패널의 `Rotate`를 누르고 Z축의 `+`로 방향을 바꿉니다.
2. `F5`로 배치를 저장합니다. `C`를 눌러 카메라를 들고 `Q`로 시점을 낮춰 보세요.
3. `1`로 컬러 영상, `2`로 깊이, `3`으로 물체별 영역을 확인합니다. 왼쪽 버튼을 한 번 누르면 세 영상이 모두 저장됩니다.
4. `B`로 편집 화면에 돌아와 `F9`를 누릅니다. 이번에는 카메라 높이를 유지하고 블록의 방향만 바꿔 다시 찍어 보세요.

<details>
<summary>조작법 더 보기</summary>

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
| `B` / `C` | 배치 편집과 탐색 전환 / 센서 화면 전환 |
| `F5` / `F9` | 배치 한 개를 덮어쓰기 / 불러오기 |
| `Esc` | 종료 |

배치는 `captures/build/layout-01.json`에 저장됩니다. 다른 실험을 따로 보관하려면 실행할 때 `--out captures/experiment-02`처럼 폴더를 지정하세요.

</details>

## 빠른 시작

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

## 한 장에 담기는 정보

MuJoCo가 계산한 물체의 위치와 자세를 Godot에서 그립니다. 카메라로 촬영할 때는 클릭 순간 화면에 표시됐던 시점에 맞춰 세 영상을 묶습니다. 작업대의 선택 표시와 조작 패널은 사진에 들어가지 않습니다.

기본 저장 위치는 `captures/build/photos/<세션>/<촬영 번호>/`입니다.

| 파일 | 내용 |
| --- | --- |
| `rgb.png` | 640 × 480 컬러 영상 |
| `depth.png` | 카메라 광축 방향의 깊이. 16비트 정수, 단위 mm, 무효값 0 |
| `instance_id.png` | 각 픽셀에 보이는 물체의 16비트 ID. 배경은 0 |
| `frame.json` | 카메라 내부·외부 파라미터, 촬영 시점, 물체별 ID와 자세 |

화면에서 깊이와 물체를 구별하기 위해 입힌 색은 미리보기용입니다. 예를 들어 빨간 블록이 다른 물체에 가려지면 `instance_id.png`에서 블록의 ID인 `10001`을 가진 픽셀 수가 줄어듭니다.

## 카메라로 로봇 움직이기

<p align="center">
  <img src="media/vision-loop.gif" width="640" alt="오른쪽 위의 고정 카메라로 팔 끝의 자홍색 표식을 관찰하며 두 관절 로봇 팔을 움직이는 실험">
  <br>
  <sub>오른쪽 위는 제어에 사용하는 고정 카메라의 시점입니다.</sub>
</p>

작은 로봇 팔 끝에 자홍색 표식을 달았습니다. 고정 카메라의 RGB 영상에서 표식의 중심을 찾고, 화면 속 목표 지점까지 얼마나 남았는지에 따라 다음 관절 각도를 조절합니다. 현재 실험은 중력이 없는 수평면에서 움직이는 두 관절과 색상 기반 제어기를 사용합니다.

```powershell
& $python spike_e.py --game --steps 500
```

<details>
<summary>선택 실험 · DOFBOT Pro 모델 가져오기</summary>

DOFBOT Pro 원본과 변환 메시를 별도로 준비하는 실험입니다. 사용 권한이 있는 `DOFBOT_Pro_V24` 구조의 USD가 있으면 아래 변환기로 메시와 로봇 정의를 생성할 수 있습니다. 소스 경로는 실제 파일 위치에 맞춰 주세요.

```powershell
& $python -m pip install usd-core==26.11 fast-simplification==0.2.0
& $python -m assets.dofbot_usd .\dofbot_pro.usd
& $python dofbot.py
```

</details>

## 코드와 검증

| 경로 | 역할 |
| --- | --- |
| [scenes](scenes) · [assets](assets) | 작업장 배치, 물체 정의와 모델 제작 |
| [physics](physics) · [core](core) | MuJoCo 물리 상태, 좌표 변환과 엔진 간 통신 |
| [godot](godot) | 작업장과 센서 렌더링, 편집 화면 |
| [sensors](sensors) | 카메라 보정값, 촬영 데이터와 로봇 동작 기록 |
| [tests](tests) | 좌표·투영·시간 일치, 저장과 복원, 실제 엔진 통합 시험 |

```powershell
& $python -m pytest -q tests/test_build.py
& $python -m pytest -q
```

전체 시험은 Godot 창을 여러 번 엽니다. DOFBOT Pro 모델을 준비하지 않은 경우 해당 실험 두 개는 건너뜁니다.

## 앞으로 해 보려는 것

목표는 직접 수집한 사진으로 작은 물체 검출 모델을 학습하고, 다시 같은 작업장에 가져와 어떤 장면에서 물체를 놓치는지 확인하는 것입니다. 현재는 작업대 배치와 수동 촬영, 센서 기반 로봇 제어까지 구현했습니다. 다음에는 자세와 시점을 지정한 반복 촬영, 데이터셋 관리, 모델의 예측과 실제 물체 영역을 비교하는 기능을 차례로 만들 계획입니다.
