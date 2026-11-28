"""Mesure simple de dérive (PSI) pour décider quand réévaluer un modèle."""

from __future__ import annotations

from typing import Any, Dict, Iterable

import numpy as np
import pandas as pd


def numeric_profile(frame: pd.DataFrame, columns: Iterable[str] | None = None, bins: int = 10) -> Dict[str, Any]:
    """Construit un profil numérique de référence avec proportions par tranche."""
    selected = list(columns) if columns is not None else list(frame.select_dtypes(include=["number"]).columns)
    profile: Dict[str, Any] = {"sample_count": int(len(frame)), "columns": {}}
    for column in selected:
        if column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce").dropna().to_numpy(dtype=float)
        if values.size == 0:
            continue
        edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1))).astype(float)
        if len(edges) < 2:
            edges = np.array([values[0] - 0.5, values[0] + 0.5])
        else:
            span = max(float(values.max() - values.min()), 1.0)
            edges[0], edges[-1] = float(values.min() - span), float(values.max() + span)
        counts, edges = np.histogram(values, bins=edges)
        profile["columns"][column] = {
            "edges": edges.tolist(),
            "proportions": (counts / max(int(counts.sum()), 1)).tolist(),
            "missing_rate": float(frame[column].isna().mean()),
        }
    return profile


def compare_profiles(reference: Dict[str, Any], current_frame: pd.DataFrame,
                     epsilon: float = 1e-6, threshold: float = 0.2) -> Dict[str, Any]:
    """Compare un profil de référence aux valeurs brutes d'un nouveau lot avec les mêmes bins."""
    results: Dict[str, Any] = {}
    for column, ref in reference.get("columns", {}).items():
        if column not in current_frame.columns:
            results[column] = {"psi": None, "status": "missing"}
            continue
        values = pd.to_numeric(current_frame[column], errors="coerce")
        valid = values.dropna().to_numpy(dtype=float)
        edges = np.asarray(ref["edges"], dtype=float)
        if valid.size == 0 or len(edges) < 2:
            results[column] = {"psi": None, "status": "insufficient_data"}
            continue
        bin_indices = np.clip(np.searchsorted(edges, valid, side="right") - 1, 0, len(edges) - 2)
        current_counts = np.bincount(bin_indices, minlength=len(edges) - 1)
        reference_props = np.asarray(ref["proportions"], dtype=float) * (1 - float(ref["missing_rate"]))
        current_props = current_counts / max(len(current_frame), 1)
        reference_props = np.append(reference_props, float(ref["missing_rate"]))
        current_props = np.append(current_props, float(values.isna().mean()))
        reference_props = np.clip(reference_props, epsilon, None)
        current_props = np.clip(current_props, epsilon, None)
        psi = float(np.sum((current_props - reference_props) * np.log(current_props / reference_props)))
        results[column] = {"psi": round(psi, 6), "status": "drift" if psi >= threshold else "ok"}
    return results
