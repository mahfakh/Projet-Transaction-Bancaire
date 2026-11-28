from __future__ import annotations
import sys
from pathlib import Path
from typing import Any, Dict
from flask import Flask, jsonify, request

MODEL_DIR=Path("/opt/ml/model")
sys.path.insert(0,str(MODEL_DIR))
app=Flask(__name__)
_scorer=None

def get_scorer():
    global _scorer
    if _scorer is None:
        from src.models.scorer import FraudScorer
        _scorer=FraudScorer(
            model_path=str(MODEL_DIR/"data/models/fraud_detector_model.joblib"),
            preprocessor_path=str(MODEL_DIR/"data/models/preprocessor.joblib"),
            config_path=str(MODEL_DIR/"config/settings.yaml"),
        )
    return _scorer

@app.route("/ping",methods=["GET","POST"])
def ping():
    try:
        get_scorer()
        return "",200
    except Exception:
        app.logger.exception("Model health check failed")
        return jsonify({"error":"model_not_ready"}),503

@app.route("/invocations",methods=["POST"])
def invocations():
    try:
        payload: Dict[str,Any]=request.get_json(force=True)
        if not isinstance(payload,dict) or not isinstance(payload.get("transaction"),dict):
            return jsonify({"error":"expected transaction object"}),400
        from src.agent.schemas import BehavioralSignals
        signals=BehavioralSignals.model_validate(payload.get("behavioral_signals",{}))
        result=get_scorer().score_transaction(payload["transaction"],signals)
        return jsonify(result.model_dump(mode="json"))
    except Exception:
        app.logger.exception("Inference failed")
        return jsonify({"error":"inference_failed"}),500
