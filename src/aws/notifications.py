"""Notifications par e-mail (SNS / SMTP / boîte d'envoi locale) et lecture du journal d'audit."""

from __future__ import annotations

import json
import smtplib
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.aws.adapter import CloudStorageAdapter
from src.config import get_config


def _storage_dir(storage_dir: Optional[Path | str] = None) -> Path:
    return Path(storage_dir) if storage_dir else get_config().storage_dir


def build_analyst_alert_email(alert: Dict[str, Any]) -> Tuple[str, str]:
    """Construit l'objet et le corps d'un e-mail d'alerte interne pour un analyste."""
    tx_id = str(alert.get("transaction_id", "N/A"))
    risk = str(alert.get("risk_level", "INVESTIGATE"))
    score = float(alert.get("fraud_score", 0.0))
    tx = alert.get("transaction_data") or {}
    amount = float(tx.get("amount", 0.0) or 0.0)
    card = str(tx.get("card4", "—"))
    holder = str(tx.get("user_or_card_key") or "non renseigné")
    inv = alert.get("llm_investigation") or {}

    subject = f"[Alerte Fraude {risk}] Transaction {tx_id} (score {score:.2f})"
    lines = [
        f"Alerte {risk} — transaction {tx_id}",
        f"ID alerte : {alert.get('alert_id', 'N/A')}",
        f"Score ML : {score:.2f}",
        f"Montant : {amount:.2f} USD · Carte : {card} · Porteur : {holder}",
        "",
    ]
    if inv:
        lines.append(f"Synthèse de l'agent ({inv.get('generated_by', 'rule_based')}) :")
        lines.append(str(inv.get("investigation_summary", "")))
        factors = inv.get("observed_risk_factors") or []
        if factors:
            lines.append("")
            lines.append("Facteurs observés :")
            lines.extend(f"- {f}" for f in factors)
        lines.append("")
        lines.append(f"Incertitude : {inv.get('uncertainty', 'MODERATE')}")
        lines.append(f"Recommandation : {inv.get('suggested_review', '')}")
    else:
        lines.append("Aucune investigation automatique disponible : revue manuelle complète requise.")
    lines.extend([
        "",
        "Rappel : aucun blocage automatique n'a été effectué. La décision finale revient à l'analyste.",
    ])
    return subject, "\n".join(lines)


def build_cardholder_verification_email(alert: Dict[str, Any]) -> Tuple[str, str]:
    """Construit un e-mail de vérification porteur sans exposer de score interne ni PII brute."""
    tx_id = str(alert.get("transaction_id", "N/A"))
    tx = alert.get("transaction_data") or {}
    amount = float(tx.get("amount", 0.0) or 0.0)
    card = str(tx.get("card4", "bancaire"))
    subject = f"Vérification de sécurité — opération {tx_id} ({amount:.2f} USD)"
    body = (
        "Bonjour,\n\n"
        f"Par mesure de sécurité, nous souhaitons confirmer une opération récente de {amount:.2f} USD "
        f"effectuée avec votre carte {card} (référence {tx_id}).\n\n"
        "Si vous êtes à l'origine de cette opération, aucune action complémentaire n'est requise "
        "après confirmation auprès de votre conseiller.\n"
        "Si vous ne reconnaissez pas cette opération, veuillez contacter immédiatement le service "
        "d'opposition bancaire.\n\n"
        "Cordialement,\n"
        "Service Prévention Fraude (prototype académique)"
    )
    return subject, body


def _append_sent_email(record: Dict[str, Any], storage_dir: Path) -> None:
    storage_dir.mkdir(parents=True, exist_ok=True)
    outbox = storage_dir / "sent_emails.json"
    existing: List[Dict[str, Any]] = []
    if outbox.exists():
        try:
            data = json.loads(outbox.read_text(encoding="utf-8"))
            if isinstance(data, list):
                existing = data
        except (json.JSONDecodeError, OSError):
            existing = []
    existing.insert(0, record)
    outbox.write_text(json.dumps(existing[:200], indent=2, ensure_ascii=False), encoding="utf-8")


def send_notification_email(
    *,
    subject: str,
    body: str,
    channel: str = "local",  # "local", "sns", ou "smtp"
    recipient: str = "",
    alert_id: Optional[str] = None,
    transaction_id: Optional[str] = None,
    template_type: str = "analyst_alert",
    storage_dir: Optional[Path | str] = None,
    sns_client: Any = None,
    smtp_client_factory: Any = None,
) -> Dict[str, Any]:
    """Envoie (ou simule localement) une notification par e-mail et l'enregistre dans l'audit."""
    cfg = get_config()
    resolved_dir = _storage_dir(storage_dir)
    clean_subject = subject.strip()
    clean_body = body.strip()
    if not clean_subject or not clean_body:
        raise ValueError("L'objet et le corps du message sont obligatoires.")

    chosen_channel = channel.lower().strip()
    target_recipient = recipient.strip() or cfg.alert_email or "analyste-fraude@exemple.local"
    provider_ref = ""
    status = "SENT"

    if chosen_channel == "sns":
        if not cfg.sns_topic_arn:
            raise RuntimeError("SNS_TOPIC_ARN n'est pas configuré pour l'envoi via AWS SNS.")
        if sns_client is None:
            import boto3
            sns_client = boto3.client("sns", region_name=cfg.aws_region)
        resp = sns_client.publish(
            TopicArn=cfg.sns_topic_arn,
            Subject=clean_subject[:100],
            Message=clean_body,
        )
        provider_ref = str(resp.get("MessageId", ""))
        target_recipient = cfg.sns_topic_arn
    elif chosen_channel == "smtp":
        if not cfg.smtp_host:
            raise RuntimeError("SMTP_HOST n'est pas configuré pour l'envoi SMTP réel.")
        if not recipient.strip() and not cfg.alert_email:
            raise ValueError("Renseignez une adresse e-mail destinataire.")
        msg = EmailMessage()
        msg["Subject"] = clean_subject
        msg["From"] = cfg.smtp_sender or cfg.smtp_user or "fraud-console@exemple.local"
        msg["To"] = target_recipient
        msg.set_content(clean_body)

        factory = smtp_client_factory or smtplib.SMTP
        with factory(cfg.smtp_host, cfg.smtp_port, timeout=15) as server:
            if hasattr(server, "ehlo"):
                server.ehlo()
            if cfg.smtp_port in (587, 25) and hasattr(server, "starttls"):
                server.starttls()
            if cfg.smtp_user and cfg.smtp_password:
                server.login(cfg.smtp_user, cfg.smtp_password)
            server.send_message(msg)
        provider_ref = f"smtp:{cfg.smtp_host}:{cfg.smtp_port}"
    elif chosen_channel == "local":
        status = "SIMULATED"
        provider_ref = "local_outbox"
    else:
        raise ValueError(f"Canal de notification inconnu : {channel!r}")

    timestamp = datetime.now().isoformat()
    record = {
        "sent_at": timestamp,
        "channel": chosen_channel,
        "status": status,
        "recipient": target_recipient,
        "subject": clean_subject,
        "body": clean_body,
        "alert_id": alert_id,
        "transaction_id": transaction_id,
        "template_type": template_type,
        "provider_ref": provider_ref,
    }
    _append_sent_email(record, resolved_dir)

    adapter = CloudStorageAdapter(
        mode="local" if storage_dir else cfg.mode,
        storage_dir=str(resolved_dir),
    )
    adapter._audit({
        "audit_timestamp": timestamp,
        "event_type": "EMAIL_NOTIFICATION_SENT",
        "channel": chosen_channel,
        "status": status,
        "recipient": target_recipient,
        "alert_id": alert_id,
        "transaction_id": transaction_id,
        "subject": clean_subject,
    })
    return record


def list_sns_subscriptions(sns_client: Any = None) -> List[Dict[str, str]]:
    """Liste les abonnés actuels du topic SNS configuré."""
    cfg = get_config()
    if not cfg.sns_topic_arn:
        return []
    if sns_client is None:
        import boto3
        sns_client = boto3.client("sns", region_name=cfg.aws_region)

    subs: List[Dict[str, str]] = []
    kwargs: Dict[str, Any] = {"TopicArn": cfg.sns_topic_arn}
    while True:
        resp = sns_client.list_subscriptions_by_topic(**kwargs)
        for sub in resp.get("Subscriptions", []):
            arn = str(sub.get("SubscriptionArn", ""))
            pending = arn.strip().lower().replace(" ", "") in ("pendingconfirmation", "")
            subs.append({
                "protocol": str(sub.get("Protocol", "")),
                "endpoint": str(sub.get("Endpoint", "")),
                "status": "En attente de confirmation" if pending else "Confirmé",
            })
        token = resp.get("NextToken")
        if not token:
            break
        kwargs["NextToken"] = token
    return subs


def subscribe_email_to_sns(
    email: str,
    storage_dir: Optional[Path | str] = None,
    sns_client: Any = None,
) -> Dict[str, str]:
    """Abonne une adresse e-mail au topic AWS SNS configuré (nécessite confirmation par clic)."""
    cfg = get_config()
    clean_email = email.strip()
    if not clean_email or "@" not in clean_email:
        raise ValueError("Saisissez une adresse e-mail valide.")
    if not cfg.sns_topic_arn:
        raise RuntimeError("SNS_TOPIC_ARN n'est pas configuré.")
    if sns_client is None:
        import boto3
        sns_client = boto3.client("sns", region_name=cfg.aws_region)

    resp = sns_client.subscribe(
        TopicArn=cfg.sns_topic_arn,
        Protocol="email",
        Endpoint=clean_email,
    )
    sub_arn = str(resp.get("SubscriptionArn", "pending confirmation"))
    resolved_dir = _storage_dir(storage_dir)
    adapter = CloudStorageAdapter(
        mode="local" if storage_dir else cfg.mode,
        storage_dir=str(resolved_dir),
    )
    adapter._audit({
        "audit_timestamp": datetime.now().isoformat(),
        "event_type": "SNS_SUBSCRIPTION_REQUESTED",
        "recipient": clean_email,
        "topic_arn": cfg.sns_topic_arn,
        "subscription_arn": sub_arn,
    })
    return {
        "email": clean_email,
        "topic_arn": cfg.sns_topic_arn,
        "subscription_arn": sub_arn,
    }


def get_sent_emails(storage_dir: Optional[Path | str] = None, limit: int = 50) -> List[Dict[str, Any]]:
    """Retourne les notifications e-mail envoyées ou simulées (plus récentes d'abord)."""
    outbox = _storage_dir(storage_dir) / "sent_emails.json"
    if not outbox.exists():
        return []
    try:
        data = json.loads(outbox.read_text(encoding="utf-8"))
        return data[:limit] if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def get_audit_logs(storage_dir: Optional[Path | str] = None, limit: int = 100) -> List[Dict[str, Any]]:
    """Lit les dernières entrées du journal d'audit local (audit_log.jsonl)."""
    path = _storage_dir(storage_dir) / "audit_log.jsonl"
    if not path.exists():
        return []
    entries: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return list(reversed(entries[-limit:]))
