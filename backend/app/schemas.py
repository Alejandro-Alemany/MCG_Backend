from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    drugs: List[str] = Field(..., description="List of drug names to analyze")


class DrugAnalysis(BaseModel):
    name: str
    url: str
    top_tokens: List[str]
    description: str | None = None


class AnalyzeResponse(BaseModel):
    results: List[DrugAnalysis]
