# Frontend Guide (Next.js)

This project now uses a structured **Next.js** frontend in `frontend-next/`.

## Stack

- Next.js (App Router)
- Recharts (interactive analytics)
- Framer Motion (smooth transitions)
- Lucide icons

## Folder

```text
frontend-next/
├── app/
│   ├── globals.css
│   ├── layout.js
│   └── page.js
├── lib/
│   ├── api.js
│   └── format.js
├── .env.example
├── next.config.mjs
└── package.json
```

## Local Run

```bash
cd frontend-next
cp .env.example .env.local
npm install
npm run dev
```

Set API URL in `.env.local`:

```text
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:5000
```

## Production Deployment (Vercel)

- Deploy with root directory set to `frontend-next`
- Set `NEXT_PUBLIC_API_BASE_URL` to your hosted Flask API

CLI:

```bash
cd frontend-next
vercel
```
