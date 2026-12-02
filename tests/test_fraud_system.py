"""Suite de tests unitaires et d'intégration du système de détection de fraude (Section 7 & 10)."""

from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import pytest
from src.agent.llm_investigator import LLMInvestigator
from src.agent.schemas import (
    AlertReview,
    AlertStatus,
    BehavioralSignals,
    DetectionResult,
    RiskLevel,
)
from src.aws.adapter import CloudStorageAdapter
from src.aws.orchestration import FraudDetectionPipeline
from src.behavioral.context_engine import BehavioralContextEngine
from src.data.preprocessor import FraudDataPreprocessor
from src.models.scorer import FraudScorer
from src.stream.generator import TransactionStreamGenerator


def test_stream_generator_validation_and_dlq(tmp_path):
    """Test F1: Validation du format des événements et file de rejet DLQ."""
    dlq_file = tmp_path / "test_dlq.json"
    gen = TransactionStreamGenerator(dlq_output_path=str(dlq_file))

    # Événement valide
    valid_evt = {"TransactionAmt": 150.0, "card4": "visa"}
    is_valid, reason = gen.validate_event(valid_evt)
    assert is_valid is True
    assert reason is None

    # Événement invalide (montant négatif)
    invalid_evt = {"TransactionAmt": -20.0, "card4": "visa"}
    is_valid, reason = gen.validate_event(invalid_evt)
    assert is_valid is False
    assert "invalide ou négatif" in reason

    # Enregistrement en DLQ
    gen.reject_event(invalid_evt, reason)
    assert len(gen.rejected_events) == 1
    assert dlq_file.exists()


def test_preprocessor_no_target_leakage():
    """Test F2: Vérifie que isFraud ne fuit jamais dans les caractéristiques."""
    prep = FraudDataPreprocessor()
    assert "isFraud" not in prep.feature_names
    assert "isFraud" not in prep.numerical_cols
    assert "isFraud" not in prep.categorical_cols


def test_scorer_inference():
    """Test F3: Inférence du modèle et bornes du score."""
    scorer = FraudScorer()
    sample_tx = {
        "TransactionID": "TEST_TX_001",
        "TransactionAmt": 120.0,
        "ProductCD": "W",
        "card1": 10000,
        "card4": "visa",
    }
    signals = BehavioralSignals(
        transactions_last_24h=1,
        avg_amount_historical=120.0,
        amount_ratio_to_avg=1.0,
    )
    result = scorer.score_transaction(sample_tx, signals)

    assert 0.0 <= result.fraud_score <= 1.0
    assert result.risk_level in [RiskLevel.LOW, RiskLevel.INVESTIGATE, RiskLevel.HIGH]
    assert result.transaction_id == "TEST_TX_001"
    assert isinstance(result.top_contributing_factors, list)


def test_behavioral_context_anomaly_detection():
    """Test F4: Détection d'anomalie de montant et changement d'équipement."""
    engine = BehavioralContextEngine()
    tx_base = {
        "card1": 9999,
        "card4": "visa",
        "addr1": 200,
        "TransactionAmt": 50.0,
        "DeviceInfo": "Device_A",
    }

    # 1ère transaction (normale)
    sig1 = engine.analyze_and_update(tx_base)
    assert sig1.transactions_last_24h == 1
    assert sig1.is_amount_abnormal is False
    assert sig1.device_changed is False

    # 2ème transaction avec montant 20x supérieur et nouveau device
    tx_spike = {
        "card1": 9999,
        "card4": "visa",
        "addr1": 200,
        "TransactionAmt": 1000.0,
        "DeviceInfo": "Device_B",
    }
    sig2 = engine.analyze_and_update(tx_spike)
    assert sig2.transactions_last_24h == 2
    assert sig2.is_amount_abnormal is True
    assert sig2.device_changed is True
    assert len(sig2.synthetic_notes) > 0  # Mention explicite des données synthétisées


def test_llm_investigator_constraints_and_structure():
    """Test F5: Contraintes de l'Agent LLM (pas de décision finale, sortie structurée)."""
    investigator = LLMInvestigator(provider="mock")
    tx_data = {
        "TransactionAmt": 1500.0,
        "card4": "mastercard",
        "DeviceInfo": "Unknown_Device",
        "P_emaildomain": "anonymous.org",
    }
    detection = DetectionResult(
        transaction_id="TX_LLM_TEST",
        model_version="lgb_test",
        fraud_score=0.88,
        risk_level=RiskLevel.HIGH,
        behavioral_signals=BehavioralSignals(
            transactions_last_24h=4,
            avg_amount_historical=100.0,
            amount_ratio_to_avg=15.0,
            is_amount_abnormal=True,
            device_changed=True,
        ),
        top_contributing_factors=["Montant critique"],
    )

    inv = investigator.investigate(tx_data, detection)

    assert inv.transaction_id == "TX_LLM_TEST"
    assert len(inv.observed_risk_factors) > 0
    assert len(inv.missing_information) > 0
    assert inv.uncertainty in ["LOW", "MODERATE", "HIGH"]
    assert "Ne constitue pas un blocage automatique" in inv.disclaimer


def test_storage_and_analyst_decision_audit(tmp_path):
    """Test F6 & F8: Enregistrement et revue humaine avec journal d'audit."""
    adapter = CloudStorageAdapter(mode="local", storage_dir=str(tmp_path / "storage"))

    alert = AlertReview(
        alert_id="ALT_TEST_100",
        transaction_id="TX_100",
        risk_level=RiskLevel.HIGH,
        fraud_score=0.85,
        status=AlertStatus.PENDING,
    )
    adapter.save_alert(alert)

    # Récupération
    alerts = adapter.get_alerts()
    assert len(alerts) == 1
    assert alerts[0]["status"] == AlertStatus.PENDING.value

    # Revue par l'analyste
    ok = adapter.update_analyst_decision(
        alert_id="ALT_TEST_100",
        new_status=AlertStatus.CONFIRMED_FRAUD,
        analyst_decision="Fraude avérée après appel",
        analyst_note="Client a confirmé vol de carte",
    )
    assert ok is True

    # Vérification du nouveau statut
    updated = adapter.get_alerts()[0]
    assert updated["status"] == AlertStatus.CONFIRMED_FRAUD.value
    assert updated["analyst_decision"] == "Fraude avérée après appel"
    assert (tmp_path / "storage" / "audit_log.jsonl").exists()


# ==========================================================
# Tests de préparation au déploiement AWS (sans appel réseau)
# ==========================================================

from decimal import Decimal

import numpy as np

from src.agent.llm_investigator import extract_json_object
from src.aws.adapter import from_dynamo, to_dynamo
from src.config import get_config


def _sample_detection(score: float = 0.88) -> DetectionResult:
    return DetectionResult(
        transaction_id="TX_AWS_TEST",
        model_version="lgb_test",
        fraud_score=score,
        risk_level=RiskLevel.HIGH,
        behavioral_signals=BehavioralSignals(
            transactions_last_24h=4, avg_amount_historical=100.0,
            amount_ratio_to_avg=15.0, is_amount_abnormal=True, device_changed=True,
        ),
    )


def test_dynamo_conversion_roundtrip():
    """Fix 1 : DynamoDB refuse les float -> conversion Decimal aller-retour sans perte."""
    data = {
        "score": 0.8731, "amount": 125.5, "count": 3, "flag": True, "none": None,
        "nan": float("nan"), "np_float": np.float32(0.25), "np_int": np.int64(7),
        "nested": {"ratios": [1.5, 2.0], "label": "HIGH"},
    }
    converted = to_dynamo(data)
    assert converted["score"] == Decimal("0.8731")  # pas d'artefact binaire
    assert isinstance(converted["np_float"], Decimal)
    assert converted["np_int"] == 7 and converted["flag"] is True
    assert converted["nan"] is None  # DynamoDB ne stocke pas NaN

    def no_float(v):
        if isinstance(v, dict):
            return all(no_float(x) for x in v.values())
        if isinstance(v, list):
            return all(no_float(x) for x in v)
        return not isinstance(v, float)
    assert no_float(converted)

    back = from_dynamo(converted)
    assert back["score"] == 0.8731 and back["count"] == 3
    assert back["nested"]["ratios"] == [1.5, 2]


class _FakeTable:
    """Imite une table DynamoDB boto3 en refusant les float comme le vrai service."""

    def __init__(self, fail: bool = False):
        self.items, self.fail = {}, fail

    def put_item(self, Item):
        if self.fail:
            raise RuntimeError("AccessDenied simulé")

        def check(v):
            if isinstance(v, float):
                raise TypeError("Float types are not supported. Use Decimal types instead.")
            for x in (v.values() if isinstance(v, dict) else v if isinstance(v, list) else []):
                check(x)
        check(Item)
        key = Item.get("alert_id") or Item.get("transaction_id")
        self.items[key] = Item

    def scan(self, **kwargs):
        return {"Items": list(self.items.values())}


def _live_adapter(fail: bool = False) -> CloudStorageAdapter:
    adapter = CloudStorageAdapter.__new__(CloudStorageAdapter)
    adapter.mode = "live"
    adapter.alerts_table = _FakeTable(fail)
    adapter.transactions_table = _FakeTable(fail)
    return adapter


def test_live_adapter_writes_decimal_and_reads_back():
    """Fix 1 : en mode live, les écritures passent la contrainte Decimal de DynamoDB."""
    adapter = _live_adapter()
    detection = _sample_detection()
    adapter.save_transaction({"TransactionAmt": 150.75, "card4": "visa"}, detection)
    adapter.save_alert(AlertReview(
        alert_id="ALT_1", transaction_id="TX_AWS_TEST", risk_level=RiskLevel.HIGH,
        fraud_score=0.88, detection_result=detection.model_dump(),
    ))
    assert adapter.get_transactions()[0]["amount"] == 150.75
    alert = adapter.get_alerts()[0]
    assert alert["fraud_score"] == 0.88 and alert["risk_level"] == "HIGH"


def test_live_adapter_does_not_swallow_errors():
    """Fix 6 : une erreur AWS doit remonter (=> retry Lambda puis DLQ), pas être juste affichée."""
    adapter = _live_adapter(fail=True)
    with pytest.raises(RuntimeError):
        adapter.save_transaction({"TransactionAmt": 10.0}, _sample_detection())


def test_config_env_overrides(monkeypatch):
    """Fix 3 : les variables d'environnement (injectées par le template AWS) priment sur settings.yaml."""
    monkeypatch.setenv("APP_MODE", "live")
    monkeypatch.setenv("ALERTS_TABLE", "FraudDetectionAlerts-prototype")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    get_config.cache_clear()
    try:
        cfg = get_config()
        assert cfg.is_live
        assert cfg.alerts_table == "FraudDetectionAlerts-prototype"
        assert cfg.aws_region == "us-east-1"
    finally:
        get_config.cache_clear()

    monkeypatch.setenv("APP_MODE", "production")
    with pytest.raises(ValueError):
        get_config()
    get_config.cache_clear()


def test_extract_json_from_llm_reply():
    """Fix 8 : le JSON est extrait même si le modèle ajoute du texte ou des balises ```json."""
    reply = 'Voici mon analyse :\n```json\n{"investigation_summary": "x", "suggested_review": "y"}\n```\nCordialement.'
    assert extract_json_object(reply)["suggested_review"] == "y"
    with pytest.raises(ValueError):
        extract_json_object("pas de JSON ici")


class _FakeBedrock:
    def __init__(self, reply=None, error=None):
        self.reply, self.error = reply, error

    def converse(self, **kwargs):
        if self.error:
            raise self.error
        return {"output": {"message": {"content": [{"text": self.reply}]}}}


def test_bedrock_success_is_labelled():
    agent = LLMInvestigator(provider="bedrock", model_id="test-model")
    agent._bedrock_client = _FakeBedrock(reply=(
        '{"investigation_summary": "Montant 15x supérieur", "observed_risk_factors": ["montant"],'
        ' "missing_information": ["3DS"], "uncertainty": "low", "suggested_review": "Appeler le client"}'
    ))
    inv = agent.investigate({"TransactionAmt": 1500.0}, _sample_detection())
    assert inv.generated_by == "bedrock:test-model"
    assert inv.uncertainty == "LOW"
    assert inv.transaction_id == "TX_AWS_TEST"


def test_bedrock_failure_falls_back_and_says_so():
    agent = LLMInvestigator(provider="bedrock", model_id="test-model")
    agent._bedrock_client = _FakeBedrock(error=RuntimeError("AccessDeniedException"))
    inv = agent.investigate({"TransactionAmt": 1500.0}, _sample_detection())
    assert inv.generated_by == "rule_based_fallback"
    assert len(inv.observed_risk_factors) > 0
    agent._bedrock_client = _FakeBedrock(reply='{"uncertainty": "LOW"}')
    assert agent.investigate({"TransactionAmt": 1.0}, _sample_detection()).generated_by == "rule_based_fallback"


class _FakeLlama:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def create_chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        return {"choices": [{"message": {"content": self.reply}}], "usage": {"completion_tokens": 20}}


def test_local_llm_success_is_labelled_and_schema_constrained(monkeypatch):
    from src.agent import llm_investigator as module
    fake = _FakeLlama(
        '{"investigation_summary": "Montant 15x supérieur", "observed_risk_factors": ["montant"],'
        ' "missing_information": ["3DS"], "uncertainty": "MODERATE", "suggested_review": "Appeler le client"}'
    )
    monkeypatch.setitem(module._LOCAL_LLM_CACHE, "fake.gguf", fake)
    monkeypatch.setenv("LOCAL_LLM_MODEL_PATH", "fake.gguf")
    inv = LLMInvestigator(provider="local").investigate({"TransactionAmt": 1500.0}, _sample_detection())
    assert inv.generated_by == "local:fake"
    assert inv.uncertainty == "MODERATE"
    assert inv.transaction_id == "TX_AWS_TEST"
    assert fake.calls[0]["response_format"]["schema"]["required"]


def test_local_llm_missing_model_falls_back_and_says_so(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCAL_LLM_MODEL_PATH", str(tmp_path / "absent.gguf"))
    monkeypatch.delenv("LOCAL_LLM_MODEL_URL", raising=False)
    inv = LLMInvestigator(provider="local").investigate({"TransactionAmt": 1500.0}, _sample_detection())
    assert inv.generated_by == "rule_based_fallback"


def test_local_llm_model_download_is_verified(monkeypatch, tmp_path):
    import hashlib
    from src.agent.llm_investigator import _ensure_local_model
    source = tmp_path / "src" / "tiny.gguf"
    source.parent.mkdir()
    source.write_bytes(b"GGUF-fake-weights")
    monkeypatch.setenv("LOCAL_LLM_MODEL_URL", source.as_uri())
    monkeypatch.setenv("LOCAL_LLM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LOCAL_LLM_MODEL_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        _ensure_local_model(str(tmp_path / "absent.gguf"))
    monkeypatch.setenv("LOCAL_LLM_MODEL_SHA256", hashlib.sha256(b"GGUF-fake-weights").hexdigest())
    path = _ensure_local_model(str(tmp_path / "absent.gguf"))
    assert Path(path).read_bytes() == b"GGUF-fake-weights"
    assert Path(path).parent == tmp_path / "cache"


def test_synthetic_generator_without_dataset(tmp_path):
    """Le générateur fonctionne sans le dataset IEEE-CIS (nécessaire pour alimenter Kinesis)."""
    gen = TransactionStreamGenerator(dataset_path=str(tmp_path / "absent.csv"), dlq_output_path=str(tmp_path / "dlq.json"))
    evt = gen.generate_event(scenario="fraud_burst")
    assert evt is not None and evt["TransactionAmt"] > 0
    assert "isFraud" not in evt  # la cible ne fuit jamais dans l'événement ingéré
    assert gen.generate_event(scenario="invalid_event") is None
    assert len(gen.rejected_events) == 1


# ==========================================================
# Fix 2 : historique des porteurs persistant (DynamoDB)
# ==========================================================

from src.behavioral.history_store import DynamoHistoryStore


class _FakeHistoryTable:
    """Imite la table DynamoDB d'historique (refuse les float comme le vrai service)."""

    def __init__(self):
        self.items = {}

    def get_item(self, Key, ConsistentRead=False):
        item = self.items.get(Key["profile_key"])
        return {"Item": item} if item else {}

    def put_item(self, Item):
        def check(v):
            if isinstance(v, float):
                raise TypeError("Float types are not supported. Use Decimal types instead.")
            for x in (v.values() if isinstance(v, dict) else v if isinstance(v, list) else []):
                check(x)
        check(Item)
        assert isinstance(Item["expires_at"], int)  # attribut TTL au format epoch
        self.items[Item["profile_key"]] = Item


def _tx(tx_id, amount, device, ts):
    return {"TransactionID": tx_id, "user_or_card_key": "USER_42", "TransactionAmt": amount,
            "DeviceInfo": device, "addr1": 299, "event_timestamp": ts}


def test_history_survives_across_lambda_invocations():
    """Deux moteurs distincts (= deux exécutions Lambda) partagent l'historique via DynamoDB."""
    table = _FakeHistoryTable()

    first_lambda = BehavioralContextEngine(history_store=DynamoHistoryStore("t", "us-east-1", table=table))
    for i, amt in enumerate([40.0, 55.0, 48.0]):
        first_lambda.analyze_and_update(_tx(f"TX_{i}", amt, "iPhone", f"2026-11-17T10:0{i}:00"))

    # Nouvelle instance : mémoire vide, seule la table relie les deux exécutions
    second_lambda = BehavioralContextEngine(history_store=DynamoHistoryStore("t", "us-east-1", table=table))
    sig = second_lambda.analyze_and_update(_tx("TX_SPIKE", 1200.0, "Linux_PC", "2026-11-17T10:05:00"))

    assert sig.transactions_last_24h == 4
    assert sig.is_amount_abnormal is True
    assert sig.device_changed is True
    assert len(table.items["USER_42"]["events"]) == 4


def test_history_is_idempotent_on_retry():
    """Une nouvelle tentative Kinesis (même TransactionID) ne compte pas la transaction deux fois."""
    engine = BehavioralContextEngine()
    engine.analyze_and_update(_tx("TX_A", 50.0, "iPhone", "2026-11-17T10:00:00"))
    first = engine.analyze_and_update(_tx("TX_B", 60.0, "iPhone", "2026-11-17T10:01:00"))
    retry = engine.analyze_and_update(_tx("TX_B", 60.0, "iPhone", "2026-11-17T10:01:00"))

    assert first.transactions_last_24h == retry.transactions_last_24h == 2
    assert len(engine.store.get("USER_42")) == 2


def test_history_window_and_cap():
    """Fenêtre de 24h respectée, fuseaux mélangés acceptés, historique plafonné."""
    engine = BehavioralContextEngine(max_history_per_card=3)
    engine.analyze_and_update(_tx("OLD", 50.0, "iPhone", "2026-11-15T09:00:00Z"))  # avec fuseau, > 24h
    for i in range(3):
        sig = engine.analyze_and_update(_tx(f"NEW_{i}", 50.0, "iPhone", f"2026-11-17T10:0{i}:00"))
    assert sig.transactions_last_24h == 3  # l'ancienne transaction est hors fenêtre
    assert [e["transaction_id"] for e in engine.store.get("USER_42")] == ["NEW_0", "NEW_1", "NEW_2"]


def test_rule_based_high_score_without_amount_deviation_is_coherent():
    """Un score critique sans anomalie de montant ne doit pas prétendre un score intermédiaire."""
    investigator = LLMInvestigator(provider="mock")
    det = DetectionResult(
        transaction_id="TX_COHERENT",
        model_version="lgb_test",
        fraud_score=0.95,
        risk_level=RiskLevel.HIGH,
        behavioral_signals=BehavioralSignals(
            transactions_last_24h=1, avg_amount_historical=450.0, amount_ratio_to_avg=1.0,
        ),
    )
    inv = investigator.investigate({"TransactionAmt": 450.0, "card4": "visa"}, det)
    assert "intermédiaire" not in inv.investigation_summary
    assert "critique" in inv.investigation_summary
    assert inv.uncertainty == "MODERATE"


def test_interactive_alert_investigation_chat_and_persistence(tmp_path, monkeypatch):
    """L'analyste peut relancer l'investigation, dialoguer avec l'agent et persister le résultat."""
    from src.agent import llm_investigator as module

    adapter = CloudStorageAdapter(mode="local", storage_dir=str(tmp_path / "storage"))
    det = _sample_detection(0.88)
    alert = AlertReview(
        alert_id="ALT_TX_AWS_TEST",
        transaction_id="TX_AWS_TEST",
        risk_level=RiskLevel.HIGH,
        fraud_score=0.88,
        transaction_data={"amount": 1500.0, "card4": "visa", "product_code": "W"},
        detection_result=det.model_dump(mode="json"),
        llm_investigation=None,
    )
    adapter.save_alert(alert)

    # 1. Investigation à la demande en mode mock puis persistance
    stored = adapter.get_alerts()[0]
    inv = LLMInvestigator(provider="mock").investigate_alert(stored)
    assert adapter.update_alert_investigation("ALT_TX_AWS_TEST", inv) is True
    assert adapter.update_alert_investigation("ALT_INCONNU", inv) is False
    updated = adapter.get_alerts()[0]
    assert updated["llm_investigation"]["generated_by"] == "rule_based"

    # 2. Questions interactives en mode mock
    reply_mock = LLMInvestigator(provider="mock").answer_alert_question(
        updated, "Propose un message de vérification client"
    )
    assert reply_mock["generated_by"] == "rule_based"
    assert "TX_AWS_TEST" in reply_mock["answer"]

    # 3. Chat via LLM local simulé + repli sur erreur
    fake = _FakeLlama("Le score de 0.88 s'explique par un montant 15x supérieur et un changement de terminal.")
    monkeypatch.setitem(module._LOCAL_LLM_CACHE, "fake_chat.gguf", fake)
    monkeypatch.setenv("LOCAL_LLM_MODEL_PATH", "fake_chat.gguf")
    reply_local = LLMInvestigator(provider="local").answer_alert_question(
        updated, "Pourquoi ce score ?", history=[{"role": "user", "content": "Salut"}]
    )
    assert reply_local["generated_by"] == "local:fake_chat"
    assert "0.88" in reply_local["answer"]

    failing_agent = LLMInvestigator(provider="bedrock", model_id="test-model")
    failing_agent._bedrock_client = _FakeBedrock(error=RuntimeError("AccessDeniedException"))
    reply_fallback = failing_agent.answer_alert_question(updated, "Quelles vérifications faire ?")
    assert reply_fallback["generated_by"] == "rule_based_fallback"
    assert "AccessDeniedException" in (reply_fallback["fallback_reason"] or "")


def test_pipeline_on_demand_skips_auto_investigation(tmp_path):
    """Avec auto_investigate=False, l'alerte est créée sans attendre le LLM."""
    pipeline = FraudDetectionPipeline(mode="local")
    pipeline.storage = CloudStorageAdapter(mode="local", storage_dir=str(tmp_path / "storage"))
    tx = TransactionStreamGenerator._synthetic_row(True)
    tx.pop("isFraud", None)
    tx["TransactionID"] = "TX_ONDEMAND"
    res = pipeline.process_transaction(tx, auto_investigate=False)
    assert res["has_alert"] is True
    assert res["investigation"] is None
    alerts = pipeline.storage.get_alerts()
    assert len(alerts) == 1 and alerts[0]["llm_investigation"] is None


def test_email_notifications_local_sns_smtp_and_audit(tmp_path, monkeypatch):
    """Envoi/simulation d'e-mails (local, SNS, SMTP) et lecture du journal d'audit."""
    from src.aws.notifications import (
        build_analyst_alert_email,
        build_cardholder_verification_email,
        get_audit_logs,
        get_sent_emails,
        send_notification_email,
    )

    alert = {
        "alert_id": "ALT_MAIL_1",
        "transaction_id": "TX_MAIL_1",
        "risk_level": "HIGH",
        "fraud_score": 0.91,
        "transaction_data": {"amount": 950.0, "card4": "visa", "user_or_card_key": "USER_7"},
        "llm_investigation": {
            "investigation_summary": "Score critique.",
            "observed_risk_factors": ["Montant élevé"],
            "uncertainty": "MODERATE",
            "suggested_review": "Appeler le porteur",
            "generated_by": "rule_based",
        },
    }
    subj_a, body_a = build_analyst_alert_email(alert)
    assert "TX_MAIL_1" in subj_a and "aucun blocage" in body_a
    subj_c, body_c = build_cardholder_verification_email(alert)
    assert "950.00" in subj_c and "0.91" not in body_c  # le score interne ne fuit pas vers le client

    storage_dir = tmp_path / "storage"
    rec_local = send_notification_email(
        subject=subj_a, body=body_a, channel="local", recipient="sec@banque.local",
        alert_id="ALT_MAIL_1", transaction_id="TX_MAIL_1", storage_dir=storage_dir,
    )
    assert rec_local["status"] == "SIMULATED"

    class _FakeSNS:
        def __init__(self):
            self.published = []

        def publish(self, TopicArn, Subject, Message):
            self.published.append((TopicArn, Subject, Message))
            return {"MessageId": "sns-msg-123"}

    monkeypatch.setenv("SNS_TOPIC_ARN", "arn:aws:sns:us-east-1:000:alerts")
    get_config.cache_clear()
    try:
        rec_sns = send_notification_email(
            subject=subj_a, body=body_a, channel="sns", storage_dir=storage_dir, sns_client=_FakeSNS()
        )
        assert rec_sns["status"] == "SENT" and rec_sns["provider_ref"] == "sns-msg-123"

        sent_messages = []

        class _FakeSMTP:
            def __init__(self, host, port, timeout=15):
                self.host, self.port = host, port

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def ehlo(self):
                pass

            def starttls(self):
                pass

            def login(self, user, pwd):
                pass

            def send_message(self, msg):
                sent_messages.append(msg)

        monkeypatch.setenv("SMTP_HOST", "smtp.example.local")
        get_config.cache_clear()
        rec_smtp = send_notification_email(
            subject=subj_c, body=body_c, channel="smtp", recipient="client@example.local",
            storage_dir=storage_dir, smtp_client_factory=_FakeSMTP,
        )
        assert rec_smtp["status"] == "SENT" and len(sent_messages) == 1
    finally:
        get_config.cache_clear()

    assert len(get_sent_emails(storage_dir)) == 3
    assert len(get_audit_logs(storage_dir)) == 3


def test_sns_subscription_helpers_and_live_audit_persistence(tmp_path, monkeypatch):
    """Abonnement SNS, liste des abonnés et écriture d'audit même en mode live."""
    from src.aws.notifications import get_audit_logs, list_sns_subscriptions, subscribe_email_to_sns

    class _FakeSNSAdmin:
        def __init__(self):
            self.subs = []

        def subscribe(self, TopicArn, Protocol, Endpoint):
            self.subs.append({"Protocol": Protocol, "Endpoint": Endpoint, "SubscriptionArn": "pending confirmation"})
            return {"SubscriptionArn": "pending confirmation"}

        def list_subscriptions_by_topic(self, TopicArn):
            return {"Subscriptions": self.subs}

    fake_sns = _FakeSNSAdmin()
    storage_dir = tmp_path / "live_storage"
    monkeypatch.setenv("SNS_TOPIC_ARN", "arn:aws:sns:us-east-1:000:alerts")
    get_config.cache_clear()
    try:
        res = subscribe_email_to_sns("analyste@exemple.com", storage_dir=storage_dir, sns_client=fake_sns)
        assert res["email"] == "analyste@exemple.com"
        subs = list_sns_subscriptions(sns_client=fake_sns)
        assert len(subs) == 1 and subs[0]["status"] == "En attente de confirmation"
    finally:
        get_config.cache_clear()

    # _audit en mode live écrit aussi dans audit_log.jsonl si le chemin est accessible
    adapter = _live_adapter()
    adapter.audit_log_file = storage_dir / "audit_log.jsonl"
    adapter._audit({"audit_timestamp": "2026-12-02T15:00:00", "event_type": "TEST_LIVE_AUDIT"})
    entries = get_audit_logs(storage_dir)
    assert any(e["event_type"] == "TEST_LIVE_AUDIT" for e in entries)
