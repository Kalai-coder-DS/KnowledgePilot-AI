# Deployment

KnowledgePilot AI can run in three ways. All three use the same code and settings.

| Where | Good for | Your documents stay |
|---|---|---|
| Your computer (`streamlit run app.py`) | Daily private use | On your computer |
| Docker (`docker compose up`) | Any server or PC with Docker | In a Docker volume on that machine |
| Streamlit Community Cloud | A free public demo for your portfolio | On Streamlit's server, until the app restarts |

Settings come from environment variables (`KP_*`, `GEMINI_API_KEY`). Locally they are
read from `.env`; on Streamlit Cloud they are pasted as "Secrets"; with Docker they come
from `.env` through `env_file`. Secrets are never built into the image or committed.

## Public demo settings

| Setting | Demo value | What it does |
|---|---|---|
| `KP_DEMO_MODE` | `true` | Shows a notice that uploads are shared and temporary. Theme choice is not saved. |
| `KP_SEED_SAMPLES` | `true` | Adds 6 fictional sample documents when the library is empty, so visitors can ask questions straight away. |
| `KP_DAILY_AI_LIMIT` | `40` | Most AI requests per day for the whole app, to protect your free Gemini quota. Resets at 00:00 UTC (5:30 AM in India). The sidebar shows how many are left. |
| `KP_ACCESS_CODE` | optional | When set, visitors must type this code first. Share it only with recruiters or reviewers. |
| `KP_MAX_FILE_MB` | `5` | Smaller uploads keep the free server responsive. |
| `KP_MAX_DOCUMENTS` | `20` | Caps the shared library. |

Search, citations and analytics work without AI requests; only answers, summaries and
comparisons use them.

## Streamlit Community Cloud

You need the GitHub repository pushed (public or private) and a free account at
<https://share.streamlit.io> signed in with GitHub.

1. Click **Create app**, then **Deploy a public app from GitHub** ("Yup, I have an app").
2. Repository: `Kalai-coder-DS/KnowledgePilot-AI`, branch `main`, main file `app.py`.
3. Optional: choose a custom app URL, such as `knowledgepilot-ai`.
4. Open **Advanced settings**. Set Python to **3.12**. In **Secrets**, paste:

   ```toml
   GEMINI_API_KEY = "paste-your-key-here"
   KP_LLM_PROVIDER = "gemini"
   KP_LLM_MODEL = "gemini-3.6-flash"
   KP_LLM_FALLBACK_MODELS = "gemini-3.5-flash"
   KP_DEMO_MODE = "true"
   KP_SEED_SAMPLES = "true"
   KP_DAILY_AI_LIMIT = "40"
   KP_MAX_FILE_MB = "5"
   KP_MAX_DOCUMENTS = "20"
   # KP_ACCESS_CODE = "choose-a-code"
   ```

   Type the key only into this box, never into a chat, issue or commit.
5. Click **Deploy**. The first start installs packages and downloads the embedding model
   (about 130 MB), which takes several minutes.

To change settings later: app menu, **Settings**, **Secrets**, then save. The app restarts.

Limits of the free tier (see Streamlit's documentation for current values): about 1 to
2.7 GB of memory, the app sleeps after 12 hours without visitors, and files are not
kept when the app restarts or wakes up. The sample documents are added again
automatically; visitor uploads and chat history are lost. This is fine for a demo, not
for real use.

## Docker

```bash
cp .env.example .env        # then put your key and settings in .env
docker compose up -d --build
```

Open <http://localhost:8501>. Data lives in the `kp-data` volume and survives restarts
and rebuilds. Stop with `docker compose down` (add `-v` only if you want to delete all data).

The image:

- uses `python:3.12-slim` and the CPU-only PyTorch build (no GPU needed);
- bakes in the embedding model, so the container works without downloading it at start;
- runs as a non-root user and reports health at `/_stcore/health`;
- contains no `.env`, secrets, database or documents (see `.dockerignore`).

It is about 3.6 GB, mostly PyTorch. If Docker Hub refuses the base image with a rate
limit (HTTP 429), use the same image from another registry:

```bash
docker build --build-arg BASE_IMAGE=public.ecr.aws/docker/library/python:3.12-slim -t knowledgepilot-ai .
```

## Privacy on a public demo

- Anyone with the link can see documents others uploaded. Upload only fictional or public files.
- Questions and up to five passages are sent to Google Gemini under your API key.
- Use a separate Gemini key for the demo and delete it in Google AI Studio if it leaks.
- The daily limit protects your quota, not your privacy. Use `KP_ACCESS_CODE` to keep the demo to people you invite.
