"""Lecture des événements rejetés pour la revue humaine de la DLQ."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from src.config import get_config

BASE_DIR = Path(__file__).resolve().parents[2]


def get_rejected_events(limit: int = 10) -> List[Dict[str, Any]]:
    """Lit les rejets locaux ou la SQS DLQ configurée sans supprimer les messages."""
    cfg = get_config()
    if cfg.mode == "local":
        path = BASE_DIR / "data" / "reports" / "dlq_rejected_transactions.json"
        if not path.exists():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        events = data if isinstance(data, list) else []
        return list(reversed(events[-limit:]))

    if not cfg.dlq_url:
        raise RuntimeError("DLQ_URL n'est pas configurée pour la console analyste.")

    import boto3

    sqs = boto3.client("sqs", region_name=cfg.aws_region)
    response = sqs.receive_message(
        QueueUrl=cfg.dlq_url,
        MaxNumberOfMessages=max(1, min(int(limit), 10)),
        WaitTimeSeconds=0,
        VisibilityTimeout=0,
        MessageSystemAttributeNames=["ApproximateReceiveCount", "SentTimestamp"],
    )

    rejected: List[Dict[str, Any]] = []
    for message in response.get("Messages", []):
        body = message.get("Body", "")
        try:
            record = json.loads(body)
            if not isinstance(record, dict):
                record = {"reason": "Le corps DLQ n'est pas un objet JSON", "raw_payload": record}
        except (json.JSONDecodeError, TypeError):
            record = {"reason": "Le corps DLQ est illisible", "raw_payload": body}
        record["message_id"] = message.get("MessageId", "")
        record["receive_count"] = message.get("Attributes", {}).get("ApproximateReceiveCount", "")
        rejected.append(record)
    return rejected
