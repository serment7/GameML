# GameML - Universal Game AI Agent Framework

A self-learning game agent framework that combines YOLO-based computer vision, LLM-powered hierarchical planning, and hardware-level input control to autonomously play games from screen pixels alone.

---

## Architecture / 아키텍처

```
┌─────────────────────────────────────────────────────┐
│                   PySide6 GUI                       │
│  Profile ─ Vision ─ Training ─ Reward ─ Log tabs    │
└───────┬──────────┬──────────────┬───────────────────┘
        │          │              │
   ┌────▼────┐ ┌───▼────┐  ┌─────▼──────┐  ┌──────────┐
   │ Vision  │ │Strategy│  │ Knowledge  │  │Emergency │
   │ Process │ │Process │  │   (RAG)    │  │  Thread  │
   ├─────────┤ ├────────┤  ├────────────┤  ├──────────┤
   │ DXCAM   │ │LLM     │  │Wiki Scraper│  │Global    │
   │ YOLO    │ │Planner │  │YouTube VLM │  │Hotkey    │
   │ Detector│ │PPO RL  │  │FAISS Store │  │Ctrl+Alt+Q│
   └─────────┘ └────────┘  └────────────┘  └──────────┘
```

## Features / 구현 사항

### 1. Vision Engine / 시각 엔진
- **Real-time screen capture** via DXCAM (GPU-accelerated, 30-60 FPS)
- **YOLO object detection** (Ultralytics YOLOv8) for game entities, UI elements
- **VLM-assisted auto-labeling** — Claude Vision analyzes YouTube gameplay frames to generate YOLO training labels for game-specific objects (assembling machines, belts, ores, health bars, etc.)
- **Coordinate mapping** — `GetClientRect` based pixel-accurate window coordinate calculation with out-of-bounds clamping

### 2. Hardware-Level Input / 하드웨어 수준 입력
- **ctypes SendInput** — Direct hardware-level keyboard and mouse signals recognized by game engines
- **Human-like interaction** — Gaussian jitter on mouse movement, variable key hold duration, Bezier curve mouse paths
- **Input state management** — Thread-safe key/mouse state tracking with composite action support

### 3. Hierarchical Strategy / 계층적 전략
- **Strategic Layer (LLM)** — Long-term goal decomposition via Claude/GPT (e.g., "reach ending" → "mine iron" → "build furnace")
- **Tactical Layer (RL)** — PPO-based agent selects concrete actions from YOLO detections
- **RAG Knowledge Grounding** — Retrieves relevant wiki/video knowledge to inform planning
- **Long-term Memory** — SQLite-based spatial and inventory memory for efficient resource management

### 4. Knowledge Sources / 지식 소스
- **Wiki Scraper** — Crawls game wiki pages with caching and rate limiting
- **YouTube Knowledge** — Downloads gameplay videos, extracts keyframes (configurable interval), describes scenes via VLM
- **Vector Store** — FAISS-based embedding search (sentence-transformers) for RAG retrieval
- **Auto Dataset Generation** — Intelligent frame sampling on HP/inventory changes for continuous learning

### 5. Safety / 안전 장치
- **Emergency shutdown** — Global hotkey (Ctrl+Alt+Q) terminates all processes within 100ms via dedicated high-priority thread
- **Watchdog heartbeat** — Automatic shutdown on process hang detection

### 6. GUI / 통합 관리 인터페이스
- **PySide6 Control Hub** — Profile management, real-time YOLO detection view, reward graphs, log dashboard
- **Knowledge builder** — One-click wiki scraping + YouTube frame extraction + VLM labeling + YOLO training pipeline
- **Multi-profile support** — Per-game configuration (window title, YOLO model, wiki/YouTube URLs, reward config)

## Project Structure / 프로젝트 구조

```
GameML/
├── main.py                    # Entry point
├── config.yaml                # Global configuration
├── gameml/
│   ├── vision/                # Screen capture, YOLO detection, VLM labeling
│   ├── input/                 # SendInput keyboard/mouse control
│   ├── strategy/              # LLM planner + PPO tactical agent
│   ├── knowledge/             # Wiki scraper, YouTube, RAG, FAISS
│   ├── gui/                   # PySide6 dashboard
│   ├── emergency/             # Global hotkey shutdown
│   └── utils/                 # LLM caller, config, logging, window
├── data/{game}/               # Per-game data (wiki cache, frames, FAISS index)
├── datasets/{game}/           # Generated YOLO training datasets
├── models/                    # YOLO model weights (.pt)
└── profiles/                  # Game profile configs (.json)
```

## Requirements / 요구 사항

- Python >= 3.10
- Windows 10/11 (DirectX screen capture, SendInput)
- CUDA-capable GPU (recommended)
- Anthropic API key (for VLM labeling)

### Install / 설치

```bash
pip install -r requirements.txt
```

### Run / 실행

```bash
set ANTHROPIC_API_KEY=sk-ant-...
python main.py
```

## Tech Stack / 기술 스택

| Category | Technology |
|---|---|
| GUI | PySide6 |
| Vision | DXCAM, Ultralytics YOLOv8, OpenCV |
| Input | ctypes (Win32 SendInput) |
| Strategy | Claude/GPT (LLM), PPO (RL), PyTorch |
| Knowledge | sentence-transformers, FAISS, BeautifulSoup, yt-dlp |
| VLM | Anthropic Claude Vision API |

---

## 한국어 설명

### 개요

GameML은 게임 화면만으로 스스로 학습하여 플레이하는 범용 게임 AI 에이전트 프레임워크입니다.

### 주요 구현 사항

1. **시각 엔진** — DXCAM 기반 실시간 화면 캡처 + YOLO 객체 탐지. Claude Vision으로 YouTube 게임플레이 프레임을 분석하여 게임 특화 객체(조립기, 벨트, 광석 등)의 YOLO 학습 데이터를 자동 생성합니다.

2. **하드웨어 입력** — ctypes SendInput으로 게임 엔진이 인식하는 하드웨어 수준 키보드/마우스 신호를 생성합니다. 가우시안 지터, 가변 키 홀드, 베지에 커브 마우스 이동으로 자연스러운 입력을 구현합니다.

3. **계층적 전략** — LLM이 장기 목표를 하위 태스크로 분해하고, PPO 강화학습 에이전트가 YOLO 탐지 결과를 바탕으로 구체적 조작을 수행합니다. RAG로 위키/영상 지식을 검색하여 전략 수립에 활용합니다.

4. **지식 소스** — 게임 위키 크롤링(캐싱 지원), YouTube 영상 키프레임 추출 + VLM 장면 분석, FAISS 벡터 검색으로 관련 지식을 실시간 검색합니다.

5. **안전 장치** — Ctrl+Alt+Q 전역 핫키로 100ms 이내 즉시 종료. 워치독 하트비트로 프로세스 행 감지 시 자동 종료합니다.

6. **통합 GUI** — 프로필 관리, YOLO 실시간 탐지 화면, 보상 그래프, 로그 대시보드를 PySide6로 구현합니다.

---

## License / 라이선스

Copyright (c) 2026. All rights reserved.

### Permitted / 허용
- **Personal use** — Free for individual, non-commercial use.
- **Research & education** — Free for academic research, coursework, and educational purposes.
- Modification and redistribution are permitted **only with proper attribution** to the original author and repository.

### Prohibited / 금지
- **Commercial use by corporations/organizations is strictly prohibited** without prior written permission from the author. This includes internal corporate use, SaaS deployment, and integration into commercial products.

### Conditions / 조건
- Redistributed or derivative works must include this license notice and a link to the original repository.
- Modified versions must clearly indicate changes made.

---

**개인 및 연구/교육 목적으로 자유롭게 사용할 수 있습니다.** 기업 및 단체의 무단 상업적 이용(내부 사용, SaaS 배포, 상용 제품 통합 포함)을 금지합니다. 사전 서면 허가 없이 상업적으로 사용할 수 없습니다. 수정 및 재배포 시 반드시 원저작자와 원본 저장소의 출처를 명시하고, 변경 사항을 표기해야 합니다.
