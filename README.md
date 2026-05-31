# Smart Vision Inspector

A real-time object detection web application powered by **YOLOv8** and **FastAPI**, with a **Streamlit** dashboard. Upload images, process videos, or stream live from a webcam — all detections returned with bounding boxes, confidence scores, and export options.

---

## Demo

> *Record a short GIF here using OBS or ShareX and embed it:*
> `![Demo](demo.gif)`

---

## Use Cases

| Industry | Application |
|---|---|
| **Manufacturing** | Visual quality inspection — detect defective parts or misaligned components on a production line |
| **Retail** | Shelf analytics — count products, detect empty slots, track inventory in real time |
| **Healthcare** | Anomaly flagging — identify foreign objects or out-of-place items in sterile environments |
| **General / Tech** | End-to-end CV pipeline demo — REST API, real-time streaming, exportable results |

---

## Architecture

```
┌─────────────────────┐        HTTP/REST        ┌──────────────────────────┐
│  Streamlit Frontend │ ──────────────────────► │  FastAPI Backend         │
│  (localhost:8501)   │                          │  (localhost:8000)        │
└─────────────────────┘                          │                          │
                                                 │  YOLOv8n model           │
                                                 │  OpenCV frame processor  │
                                                 │  MJPEG webcam stream     │
                                                 └──────────────────────────┘
```

---

## Features

- **Image detection** — upload any image, receive JSON + annotated image with bounding boxes
- **Video detection** — upload a video, download the annotated result
- **Live webcam stream** — MJPEG feed with real-time detections at the `/stream` endpoint
- **Confidence slider** — filter out low-confidence predictions
- **Class filter** — show only the object types you care about
- **Export results** — download as JSON or CSV for downstream analysis
- **Summary stats** — per-class count, average confidence, and inference time (ms)
- **Swagger UI** — interactive API docs auto-generated at `/docs`
- **Docker support** — one-command deployment with `docker-compose up`

---

## Quick Start

### Option 1: Local (Python)

```bash
# 1. Clone and enter the project
git clone <your-repo-url>
cd smart-vision-inspector

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Start the backend (downloads YOLOv8n weights on first run)
uvicorn app.main:app --reload

# 5. In a second terminal, start the frontend
streamlit run frontend/streamlit_app.py
```

Open **http://localhost:8501** for the dashboard, **http://localhost:8000/docs** for the API.

### Option 2: Docker

```bash
docker-compose up --build
```

- Dashboard: http://localhost:8501
- API docs: http://localhost:8000/docs

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/classes` | List all detectable class names |
| `POST` | `/detect/image` | Detect objects → JSON response |
| `POST` | `/detect/image/annotated` | Detect objects → annotated JPEG |
| `POST` | `/detect/image/export` | Detect objects → JSON or CSV download |
| `POST` | `/detect/video` | Process video → annotated MP4 |
| `GET` | `/stream` | Live MJPEG webcam stream |

All endpoints accept `?confidence=0.25` and `?classes=person,car` query parameters.

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Performance

| Metric | Value (CPU) |
|---|---|
| Model | YOLOv8n (6 MB) |
| Inference per frame | ~40–80 ms |
| Webcam FPS | 12–25 FPS |

Swap `yolov8n.pt` → `yolov8s.pt` / `yolov8m.pt` in `detector.py` for better accuracy at higher compute cost.

---

## Tech Stack

- **YOLOv8** (Ultralytics) — state-of-the-art object detection
- **FastAPI** — async REST API with auto-generated docs
- **OpenCV** — image/video I/O and annotation
- **Streamlit** — rapid UI for ML demos
- **Docker** — reproducible deployment

---

## Project Structure

```
smart-vision-inspector/
├── app/
│   ├── main.py          # FastAPI routes
│   ├── detector.py      # YOLOv8 wrapper
│   ├── schemas.py       # Pydantic models
│   └── utils.py         # Drawing & export helpers
├── frontend/
│   └── streamlit_app.py # Streamlit dashboard
├── tests/
│   └── test_detector.py # Unit tests
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## License

MIT
