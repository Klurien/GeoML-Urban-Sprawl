# GeoML Urban Sprawl Analyzer

Satellite-image urban sprawl detection with AI-generated policy memos. Built for
the GeoML Datathon 2026.

**Demo:** [geomi-urban-sprawl.vercel.app](https://geomi-urban-sprawl.vercel.app)

## What it does

Upload a satellite image and the app:

1. Segments built-up / concrete areas and returns a binary mask.
2. Calculates built-up pixel count, total pixels and urban percentage.
3. Generates a short policy memo for a county governor using an LLM.
4. Stores each analysis in PostgreSQL so past reports can be reviewed.

## Interfaces

| Entry point | Description |
| --- | --- |
| `api/index.py` | FastAPI app + single-page upload UI, SQLAlchemy persistence and history endpoints |
| `app.py` / `run.py` | Gradio prototype using torchvision DeepLabV3-ResNet50 for the segmentation mask |

The FastAPI pipeline estimates built-up area with a colour/brightness heuristic
in `utils/ml_client.py` and calls the Hugging Face Inference Providers router
(`deepseek-ai/DeepSeek-R1`) for the policy memo. The Gradio prototype uses the
pretrained DeepLabV3 model directly.

## Architecture

```
Browser → FastAPI (api/index.py) → utils/ml_client.py  → mask + urban %
                                → utils/llm_client.py  → policy memo
                                → PostgreSQL (SQLAlchemy) → analysis history
```

## Quick start

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file:

```env
HF_TOKEN=hf_...
DATABASE_URL=postgresql://user:password@host:5432/database
```

Run the web app:

```bash
uvicorn api.index:app --reload
```

Or run the Gradio prototype:

```bash
python app.py
```

The interactive page is served at `http://localhost:7860` for Gradio and
`http://localhost:8000` for FastAPI.

## Environment variables

| Variable | Required | Purpose |
| --- | --- | --- |
| `HF_TOKEN` | Yes (for reports) | Hugging Face token for the policy memo model |
| `DATABASE_URL` | Yes (for persistence) | PostgreSQL connection string |

If `HF_TOKEN` is missing the app returns a clear configuration message instead
of a fabricated report.

## Repository layout

```
api/         FastAPI routes, SQLAlchemy models, schemas and database setup
utils/       Segmentation heuristic, model loader and Hugging Face client
data/        Sample GeoJSON polygons and image fetch helpers
app.py       Gradio prototype
index.html   Static landing page
```

## Notes

- This project was built for a datathon and is a prototype, not a certified
  planning tool.
- Segmentation output is a heuristic estimate and should not be treated as a
  survey-grade measurement.
