# 🖐️ Real-Time Sign Language Recognition

Real-time American Sign Language (ASL) **fingerspelling** recognition from a
webcam — built as the graduation project for the **DEPI · Microsoft Machine
Learning Program**.

The system reads **hand landmarks** (not raw pixels), which makes it fast, tiny,
and robust to background, lighting, camera, and skin tone. It ships end-to-end:
a training notebook, a trained model, a FastAPI backend, and a live web client.

<p align="center"><em>MediaPipe → 21 landmarks → normalize → static-pose MLP → letter → word</em></p>

---

## ✨ Highlights

- **Static-pose recognition** — a single **MLP** classifies the **24 static ASL
  letters** (`A–I, K–Y`) from hand landmarks.
- **Landmark-based** — 21 MediaPipe hand landmarks → a 63-D vector, normalized to
  be **translation- and scale-invariant**.
- **Stable & real-time** — runs on CPU; a temporal majority vote removes flicker,
  a confidence gate suppresses uncertain frames, and a word builder turns letters
  into text.
- **Production-shaped** — the exact preprocessing/inference code that trained the
  model is imported **verbatim** by the backend. No rewrite, no drift.

> **Static-only design.** The two motion letters **`J`** and **`Z`** require
> movement and are **not** part of this model — they are intentionally out of
> scope so every prediction is a stable, single-frame pose.

---

## 👥 Team

| Member | Role |
|---|---|
| **Ahmed Abd El-Ghafar Slama** | ML / model design · notebook |
| **Ahmed Hassan Mohamed** | Backend / API |
| **Yara Ahmed Mohamed Abdelall** | Frontend / UX |
| **Salwa Wael Mohammed Elkordy** | Data / evaluation · documentation |

---

## 🏗️ Architecture

```
 Webcam frame
      │
      ▼
 MediaPipe HandLandmarker (Tasks API) ──► 21 (x, y, z) landmarks
      │
      ▼
 Normalization  (wrist-relative + scale-invariant)  ──► 63-D vector
      │
      ▼
 StandardScaler ──► Static MLP  (Dense 256→128→64 → Softmax, 24 classes)
      │
      ▼
 confidence gate → temporal smoothing (majority vote) → letter → Word Builder → text
```

---

## 📁 Repository structure

```
.
├── Real-Time Sign Language Recognition.ipynb   # end-to-end training notebook (Colab)
├── Real-Time Sign Language Recognition/        # trained model bundle
│   ├── StaticModel.keras
│   ├── StaticScaler.pkl    StaticLabelEncoder.pkl
│   ├── asl_landmarks.py    asl_inference.py          # reusable ML code
│   ├── hand_landmarker.task
│   ├── class_mapping.json  config.json
├── backend/          # FastAPI service (imports the model code verbatim)
│   ├── app.py  requirements.txt  Dockerfile  run.sh  run.bat
├── frontend/         # zero-build web client (webcam → live translation)
│   ├── index.html  styles.css  app.js
├── docs/
│   ├── API.md              # full REST/WebSocket reference
│   └── BUSINESS_IMPACT.md  # business impact & practical use
└── presentation/     # DEPI defense deck
```

---

## 🧠 Model & classes

- **Static letters (MLP):** `A B C D E F G H I K L M N O P Q R S T U V W X Y` (24 classes)
- **Not modelled:** `J`, `Z` (motion letters), and `space` / `delete` / `nothing`
  (text editing is driven from the UI; "no hand" is detected directly).
- Input: 21 landmarks × (x, y, z) = **63** features.
- Dataset: [ASL Alphabet (Kaggle)](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)

---

## 🚀 Quick start

### 1) Train / reproduce (optional)
Open **`Real-Time Sign Language Recognition.ipynb`** in Google Colab and *Run all*.
It downloads the dataset, extracts landmarks, trains the static MLP, and exports
the `Real-Time Sign Language Recognition/` bundle. (A trained bundle is already
included.)

### 2) Backend (API)
```bash
cd backend
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
./run.sh                                                # Windows: run.bat
# API on http://localhost:8000  ·  interactive docs at /docs
```

### 3) Frontend (web client)
```bash
cd frontend
python -m http.server 5500
# open http://localhost:5500  → Start camera
```

### Docker (backend)
```bash
docker build -t asl-api -f backend/Dockerfile .
docker run -p 8000:8000 asl-api
```

---

## 🔌 API at a glance

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | liveness + model status |
| `GET` | `/config` | feature dim, classes, thresholds |
| `POST` | `/predict` | classify one frame (base64 JSON) |
| `POST` | `/predict/file` | classify one frame (file upload) |
| `POST` | `/predict/landmarks` | classify from client-side landmarks |
| `POST` | `/word/edit` | space / backspace / clear |
| `POST` | `/reset` | clear a session |
| `WS` | `/ws` | stream frames → predictions |

Full reference with schemas and examples: [`docs/API.md`](docs/API.md).

**Prediction response**
```json
{ "letter": "A", "confidence": 0.97, "source": "static",
  "stability": 0.9, "word": "CAB", "hand_detected": true, "landmarks": [ /* 21×[x,y] */ ] }
```

---

## 💡 Usage tips

- Hold a letter steady for ~1 second to type it; **release your hand** before
  repeating the same letter.
- Low-confidence frames (during hand transitions) are reported as "no letter", so
  wrong letters don't flash while you move between poses.

---

## 💼 Business impact

A camera-only, real-time accessibility tool for deaf and hard-of-hearing users at
service counters, clinics, schools, and in apps — scaling instant, low-cost
communication where human interpreters can't. See
[`docs/BUSINESS_IMPACT.md`](docs/BUSINESS_IMPACT.md).

---

## ⚠️ Limitations

- Scope is the ASL **static alphabet** (24 fingerspelled letters), not full
  sign-language grammar.
- The motion letters `J` and `Z` are out of scope in this static-only version.
- An **assistive aid**, not a replacement for professional interpreters in
  high-stakes settings.

---

## 🛠️ Tech stack

**ML:** Python, TensorFlow/Keras, MediaPipe (Tasks HandLandmarker), scikit-learn,
NumPy · **Backend:** FastAPI, Uvicorn, OpenCV · **Frontend:** HTML/CSS/vanilla JS,
WebSocket, Canvas · **Tooling:** Google Colab, Docker.

## 🙏 Acknowledgments

DEPI (Digital Egypt Pioneers Initiative) & the Microsoft Machine Learning Program;
the Kaggle *ASL Alphabet* dataset; Google MediaPipe.
