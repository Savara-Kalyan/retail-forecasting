import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from api.predictor import predictor
from api.schemas import (
    PredictRequest, PredictResponse,
    BatchPredictRequest, BatchPredictResponse,
    ModelInfoResponse, HealthResponse,
)

BASE_DIR = os.path.dirname(__file__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        predictor.load()
    except FileNotFoundError as e:
        print(f"WARNING: {e}")
    yield


app = FastAPI(
    title="Product Sales Forecasting API",
    description="Predicts daily store sales using store attributes, date features, and historical sales patterns.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def dashboard(request: Request):
    return templates.TemplateResponse("index.html", {
        "request":     request,
        "model_name":  predictor.model_name,
        "model_ready": predictor.is_ready,
    })


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    return HealthResponse(
        status="ok" if predictor.is_ready else "degraded",
        model_loaded=predictor.is_ready,
        model_name=predictor.model_name,
        version=app.version,
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["System"])
async def model_info():
    if not predictor.is_ready:
        raise HTTPException(status_code=503, detail="Model not loaded. Run the ML notebook first.")
    return ModelInfoResponse(
        model_type=type(predictor.model).__name__,
        model_name=predictor.model_name,
        n_features=len(predictor.feature_cols),
        features=predictor.feature_cols,
        train_date_range="2018-01-01 to 2019-05-31",
        description="Trained on 365 retail stores across 4 regions.",
    )


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
async def predict(payload: PredictRequest):
    if not predictor.is_ready:
        raise HTTPException(status_code=503, detail="Model not loaded. Run the ML notebook first.")
    try:
        start = time.perf_counter()
        data  = payload.model_dump()
        pred  = predictor.predict_one(data)
        data['_latency_ms'] = round((time.perf_counter() - start) * 1000, 2)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return PredictResponse(
        store_id=payload.store_id,
        date=payload.date,
        predicted_sales=pred,
        model_used=predictor.model_name,
        inputs=data,
    )


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["Prediction"])
async def predict_batch(payload: BatchPredictRequest):
    if not predictor.is_ready:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    try:
        records = [r.model_dump() for r in payload.records]
        preds   = predictor.predict_batch(records)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return BatchPredictResponse(
        count=len(preds),
        model_used=predictor.model_name,
        predictions=[
            {'store_id': rec['store_id'], 'date': rec['date'],
             'store_type': rec['store_type'], 'predicted_sales': p}
            for rec, p in zip(records, preds)
        ],
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
