# NVMe Health Core

Professional predictive analytics stack for NVMe fleet failure intelligence.

Created by **LabManNIE**.

---

## What This Project Is

NVMe Health Core predicts failure patterns from storage telemetry and delivers:

- Fast ML training pipeline with profile-based runtime control (`quick`, `balanced`, `full`)
- Production Flask API for inference and fleet analytics
- Modern **Next.js** dashboard (`frontend-next`) with responsive layout, smooth animations, and interactive charts
- Detailed multi-page PDF reporting endpoint for executive and engineering review

---

## Architecture

```text
Next.js Frontend (frontend-next)  --->  Flask API (server.py)  --->  Trained Model Artifacts
                                         |                        (nvme_model.pkl, encoders, metadata)
                                         |
                                         --->  Dataset Analytics + PDF Report Generation
```

---

## Repository Layout

```text
.
├── frontend-next/                  # Next.js frontend (primary UI)
├── server.py                       # Flask REST API
├── model_training.py               # Training + evaluation + artifact export
├── NVMe_Drive_Failure_Dataset.csv  # Source dataset
├── nvme_model.pkl                  # Trained model artifact
├── nvme_encoders.pkl               # Label encoders
├── model_metadata.json             # Metrics + feature metadata
├── requirements.txt                # Python backend/training deps
├── requirements_frontend.txt       # Compatibility duplicate of backend deps
├── SECURITY.md
└── LICENSE
```

---

## Local Setup

### 1. Python environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Train model

```powershell
python model_training.py --profile balanced
```

### 3. Start Flask API

```powershell
python server.py
```

API base URL: `http://127.0.0.1:5000`

### 4. Start Next.js frontend

```powershell
cd frontend-next
copy .env.example .env.local
npm install
npm run dev
```

Frontend URL: `http://localhost:3000`

---

## Training Speed Profiles

`model_training.py` now supports runtime-oriented profiles:

- `quick`: fastest iteration, light CV sample
- `balanced`: default profile (recommended)
- `full`: most exhaustive CV + larger ensemble

Examples:

```powershell
python model_training.py --profile quick
python model_training.py --profile balanced
python model_training.py --profile full
```

More controls:

```powershell
python model_training.py --profile balanced --cv-folds 3 --cv-sample-frac 0.6 --max-cv-rows 6000
python model_training.py --profile quick --skip-cv
```

---

## API Endpoints

- `GET /api/health` - service/model readiness
- `GET /api/metadata` - model metrics + options
- `POST /api/predict/single` - single drive simulation
- `POST /api/predict/batch/csv` - batch fleet inference from CSV
- `GET /api/dataset/stats` - analytics snapshot from training dataset
- `POST /api/report/pdf` - generate detailed multi-page PDF report

---

## Deploying Frontend on Vercel

This repo is a monorepo-style setup. Deploy only `frontend-next` to Vercel.

### Via Vercel Dashboard

1. Import your Git repo into Vercel.
2. Set **Root Directory** to `frontend-next`.
3. Add environment variable:
   - `NEXT_PUBLIC_API_BASE_URL=https://<your-backend-domain>`
4. Deploy.

### Via Vercel CLI

```bash
cd frontend-next
vercel
```

For CI/prebuilt workflows, Vercel also documents:

```bash
vercel build && vercel deploy --prebuilt
```

Reference: https://vercel.com/kb/guide/deploying-locally-built-nextjs

---

## Deploying Backend (Flask)

Deploy `server.py` to a Python host (Render/Railway/Fly/etc.) and point frontend env to that URL.

Suggested production command:

```bash
gunicorn -w 2 -b 0.0.0.0:$PORT server:app
```

Recommended production steps:

- Use HTTPS only
- Restrict CORS to your frontend domain(s)
- Keep model artifacts in deployment bundle
- Monitor request latency for `/api/predict/batch/csv` and `/api/report/pdf`

---

## Report Engine

`POST /api/report/pdf` now generates long-form reporting with:

- Cover + executive summary
- Model performance overview
- Vendor and firmware risk tables
- Priority anomaly queue
- Confidence band analysis
- Dataset intelligence snapshot
- Detailed inventory appendix (multi-page)

The report is designed to produce a **10+ page** output when enough fleet data is supplied.

---

## Security

See [SECURITY.md](./SECURITY.md) for vulnerability reporting and security practices.

---

## License

MIT License - see [LICENSE](./LICENSE).
