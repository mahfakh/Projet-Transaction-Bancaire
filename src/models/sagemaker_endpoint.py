from __future__ import annotations
import json
from typing import Any, Dict
import boto3
from botocore.config import Config
from src.agent.schemas import BehavioralSignals, DetectionResult
from src.config import get_config

class SageMakerFraudScorer:
    """Invokes the SageMaker real-time endpoint and validates its response."""
    def __init__(self, endpoint_name: str) -> None:
        self.endpoint_name = endpoint_name
        self.client = boto3.client(
            "sagemaker-runtime", region_name=get_config().aws_region,
            config=Config(connect_timeout=3, read_timeout=70,
                          retries={"max_attempts": 2, "mode": "standard"}),
        )
    def score_transaction(self, tx_dict: Dict[str, Any],
                          behavioral_signals: BehavioralSignals) -> DetectionResult:
        payload = {"transaction": tx_dict,
                   "behavioral_signals": behavioral_signals.model_dump(mode="json")}
        response = self.client.invoke_endpoint(
            EndpointName=self.endpoint_name, ContentType="application/json",
            Accept="application/json",
            Body=json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8"),
        )
        return DetectionResult.model_validate(json.loads(response["Body"].read()))
