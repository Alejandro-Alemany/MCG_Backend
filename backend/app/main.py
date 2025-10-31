from __future__ import annotations

import logging

import requests
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from .drug_service import DrugInfoError, analyze_drugs
from .schemas import AnalyzeRequest, AnalyzeResponse


logger = logging.getLogger(__name__)

app = FastAPI(title="Health Assistant API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check() -> dict:
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
    try:
        results = await run_in_threadpool(analyze_drugs, request.drugs)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DrugInfoError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except requests.HTTPError as exc:
        logger.exception("Upstream HTTP error")
        raise HTTPException(status_code=502, detail="Upstream service error") from exc
    except requests.RequestException as exc:
        logger.exception("Upstream request error")
        raise HTTPException(status_code=502, detail="Upstream service error") from exc
    return AnalyzeResponse(results=results)
