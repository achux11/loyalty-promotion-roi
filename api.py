"""Serve the recommendations written by `python recommend.py`.

    pip install fastapi uvicorn
    uvicorn api:app --reload
    curl localhost:8000/recommend/1?task=new
"""
from __future__ import annotations

import os
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException

app = FastAPI(title="Loyalty product recommender")


@lru_cache(maxsize=1)
def _recs() -> pd.DataFrame:
    return pd.read_csv(os.environ.get("RECS_PATH", "outputs/recommendations.csv"))


@app.get("/health")
def health() -> dict:
    df = _recs()
    return {"status": "ok", "households": int(df.household_key.nunique()), "rows": int(len(df)),
            "models": sorted(df.model.unique().tolist())}


@app.get("/recommend/{household_key}")
def recommend(household_key: int, task: str = "new", k: int = 10) -> dict:
    if task not in ("new", "again"):
        raise HTTPException(422, "task must be 'new' or 'again'")
    df = _recs()
    rows = df[(df.household_key == household_key) & (df.task == task)].sort_values("rank").head(k)
    if rows.empty:
        raise HTTPException(404, f"no {task} recommendations for household {household_key}")
    cols = [c for c in ["rank", "product_id", "commodity_desc", "sub_commodity_desc", "score"] if c in rows.columns]
    return {"household_key": household_key, "task": task, "model": rows.model.iloc[0],
            "items": rows[cols].to_dict(orient="records")}
