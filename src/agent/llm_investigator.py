"""Agent LLM d'investigation de fraude (F5).

Règles impératives :
- Déclenché uniquement lorsque le score ML ou les signaux requièrent une investigation
- Ne reçoit que les données strictement nécessaires et pseudonymisées (moindre privilège)
- Ne modifie JAMAIS le score ML
- Ne prend AUCUNE décision finale et n'effectue aucun blocage réel
- Produit une sortie rigoureusement structurée (LLMInvestigation) :
    * Synthèse factuelle
    * Facteurs de risque observés
    * Informations manquantes
    * Niveau d'incertitude
    * Recommandation pour l'analyste humain
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.agent.schemas import (
    BehavioralSignals,
    DetectionResult,
    LLMInvestigation,
    RiskLevel,
)
from src.agent.prompts import SYSTEM_PROMPT, build_user_prompt
from src.config import get_config

VALID_UNCERTAINTY = {"LOW", "MODERATE", "HIGH"}


def extract_json_object(text: str) -> Dict[str, Any]:
    """Extrait le premier objet JSON d'une réponse de LLM.

    Les modèles ajoutent parfois du texte ou des balises ```json autour de l'objet :
    on isole la partie entre la première '{' et la dernière '}'.
    """
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("Aucun objet JSON trouvé dans la réponse du modèle")
    return json.loads(cleaned[start : end + 1])


class LLMInvestigator:
    """Agent d'investigation contraint pour la revue des alertes (F5)."""

    def __init__(
        self,
        provider: Optional[str] = None,  # "mock", "bedrock" ou "local" ; par défaut : configuration (LLM_PROVIDER)
        aws_region: Optional[str] = None,
        model_id: Optional[str] = None,
    ) -> None:
        cfg = get_config()
        self.provider = (provider or cfg.llm_provider).lower()
        self.aws_region = aws_region or cfg.aws_region
        self.model_id = model_id or cfg.bedrock_model_id
        self.temperature = cfg.llm_temperature
        self.max_tokens = cfg.llm_max_tokens
        self._bedrock_client = None
        self.local_model_path = os.environ.get("LOCAL_LLM_MODEL_PATH") or str(DEFAULT_LOCAL_MODEL_PATH)

    def build_prompt_context(
        self,
        tx_data: Dict[str, Any],
        detection: DetectionResult,
    ) -> Dict[str, Any]:
        """Prépare un contexte minimal, pseudonymisé et nettoyé pour le LLM (F5 & F9)."""
        # Masquage et sélection stricte
        signals = detection.behavioral_signals
        context = {
            "transaction_id": detection.transaction_id,
            "fraud_score_ml": round(detection.fraud_score, 4),
            "risk_level": detection.risk_level.value,
            "amount": float(tx_data.get("TransactionAmt", tx_data.get("amount", 0.0))),
            "currency": str(tx_data.get("currency", "USD")),
            "card_network": str(tx_data.get("card4", "Inconnu")),
            "product_code": str(tx_data.get("ProductCD", "N/A")),
            # Ne pas envoyer la valeur brute du fingerprint au fournisseur LLM.
            "device_present": bool(tx_data.get("DeviceInfo", tx_data.get("device_info"))),
            "email_domain": str(tx_data.get("P_emaildomain", "Non renseigné")),
            "behavioral_context": {
                "transactions_last_24h": signals.transactions_last_24h,
                "historical_mean_amount": signals.avg_amount_historical,
                "ratio_to_habitual_amount": signals.amount_ratio_to_avg,
                "is_amount_abnormal": signals.is_amount_abnormal,
                "device_changed": signals.device_changed,
                "location_changed": signals.location_changed,
            },
            "model_contributing_factors": detection.top_contributing_factors,
        }
        return context

    def investigate(
        self,
        tx_data: Dict[str, Any],
        detection: DetectionResult,
    ) -> LLMInvestigation:
        """Exécute l'investigation et retourne le rapport structuré."""
        context = self.build_prompt_context(tx_data, detection)

        if self.provider == "bedrock":
            return self._call_bedrock(context)
        elif self.provider == "local":
            return self._call_local_llm(context)
        else:
            return self._generate_structured_analysis(context)

    def _generate_structured_analysis(self, ctx: Dict[str, Any]) -> LLMInvestigation:
        """Générateur d'investigation déterministe et conforme aux contraintes (mode local sans frais)."""
        factors: List[str] = []
        missing: List[str] = []
        b_ctx = ctx["behavioral_context"]
        score = ctx["fraud_score_ml"]
        amt = ctx["amount"]

        # Analyse des signaux factuels observés
        if score >= 0.70:
            factors.append(f"Score ML critique ({score:.2f}) signalant une forte anomalie multifactorielle.")
        elif score >= 0.25:
            factors.append(f"Score ML modéré ({score:.2f}) au-dessus du seuil de surveillance.")

        if b_ctx["is_amount_abnormal"]:
            factors.append(
                f"Montant inhabituel ({amt:.2f} USD) représentant {b_ctx['ratio_to_habitual_amount']:.1f}x la moyenne historique ({b_ctx['historical_mean_amount']:.2f} USD)."
            )

        if b_ctx["transactions_last_24h"] > 3:
            factors.append(
                f"Fréquence élevée : {b_ctx['transactions_last_24h']} transactions enregistrées sur les dernières 24h (vélocité anormale)."
            )

        if b_ctx["device_changed"]:
            factors.append("Changement d'équipement de connexion détecté, sans transmettre son identifiant brut.")

        email = ctx["email_domain"]
        if email not in ["Non renseigné", "gmail.com", "yahoo.com", "hotmail.com"]:
            factors.append(f"Domaine de messagerie atypique ({email}).")

        # Identification objective des informations manquantes
        missing.append("Confirmation directe du porteur de carte (contact client / 3-D Secure non renseigné).")
        if not ctx["device_present"]:
            missing.append("Détails d'empreinte numérique du terminal (Device Fingerprint absent).")
        missing.append("Historique d'adresses de livraison antérieures pour comparaison avec addr1.")

        # Détermination du niveau d'incertitude
        if score >= 0.80 and b_ctx["is_amount_abnormal"]:
            uncertainty = "LOW"
            summary = (
                f"La transaction {ctx['transaction_id']} présente une convergence forte de signaux d'alerte : "
                f"un score ML de {score:.2f} conjugué à un saut de montant de {b_ctx['ratio_to_habitual_amount']:.1f}x "
                f"par rapport aux habitudes du compte et une vélocité inhabituelle."
            )
            suggested = "Contacter immédiatement le porteur par SMS/App pour authentification avant confirmation commerciale."
        elif score >= 0.35 or b_ctx["is_amount_abnormal"]:
            uncertainty = "MODERATE"
            summary = (
                f"La transaction {ctx['transaction_id']} présente des écarts notables par rapport à l'historique "
                f"(montant de {amt:.2f} USD vs moyenne de {b_ctx['historical_mean_amount']:.2f} USD), "
                f"avec un score de risque ML intermédiaire de {score:.2f}."
            )
            suggested = "Vérifier la concordance de l'adresse de facturation et solliciter une validation renforcée si nécessaire."
        else:
            uncertainty = "HIGH"
            summary = (
                f"La transaction {ctx['transaction_id']} présente un score de risque ML faible ({score:.2f}) "
                f"sans rupture comportementale majeure constatée."
            )
            suggested = "Revue de routine sans blocage requis."

        if not factors:
            factors.append("Aucun facteur critique détecté sur les caractéristiques observées.")

        return LLMInvestigation(
            transaction_id=ctx["transaction_id"],
            investigation_summary=summary,
            observed_risk_factors=factors,
            missing_information=missing,
            uncertainty=uncertainty,
            suggested_review=suggested,
            generated_by="rule_based",
        )

    def _call_bedrock(self, ctx: Dict[str, Any]) -> LLMInvestigation:
        """Appel AWS Bedrock via l'API Converse (indépendante du fournisseur de modèle).

        En cas d'échec (accès refusé dans le sandbox, réponse non conforme...), on bascule
        sur l'analyse déterministe, mais en le signalant explicitement dans `generated_by`
        pour que l'analyste et le rapport sachent quelle méthode a produit l'explication.
        """
        try:
            if self._bedrock_client is None:
                import boto3
                self._bedrock_client = boto3.client("bedrock-runtime", region_name=self.aws_region)

            if not self.model_id:
                raise ValueError("BEDROCK_MODEL_ID doit être défini lorsque LLM_PROVIDER=bedrock")
            resp = self._bedrock_client.converse(
                modelId=self.model_id,
                system=[{"text": SYSTEM_PROMPT}],
                messages=[{
                    "role": "user",
                    "content": [{"text": build_user_prompt(ctx)}],
                }],
                inferenceConfig={"maxTokens": self.max_tokens, "temperature": self.temperature},
            )
            raw_text = resp["output"]["message"]["content"][0]["text"]
            return investigation_from_llm_text(ctx, raw_text, f"bedrock:{self.model_id}")
        except Exception as e:
            print(f"[LLM Agent] Bedrock indisponible, bascule sur l'analyse déterministe : {type(e).__name__}: {e}")
            result = self._generate_structured_analysis(ctx)
            return result.model_copy(update={"generated_by": "rule_based_fallback"})

    def _call_local_llm(self, ctx: Dict[str, Any]) -> LLMInvestigation:
        """LLM open source exécuté dans le processus (llama.cpp), sans service externe.

        Utilisé sur AWS lorsque Bedrock est bloqué : le modèle GGUF est embarqué dans l'image
        Lambda. La sortie est contrainte par un schéma JSON (grammaire llama.cpp), puis validée
        comme une réponse Bedrock. En cas d'échec, repli déterministe signalé.
        """
        try:
            llm = _load_local_llm(self.local_model_path)
            started = time.perf_counter()
            resp = llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(ctx)},
                ],
                response_format={"type": "json_object", "schema": INVESTIGATION_JSON_SCHEMA},
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            raw_text = resp["choices"][0]["message"]["content"]
            print(json.dumps({"event_type": "LOCAL_LLM_GENERATED",
                              "seconds": round(time.perf_counter() - started, 1),
                              "completion_tokens": resp.get("usage", {}).get("completion_tokens")}))
            return investigation_from_llm_text(ctx, raw_text, f"local:{Path(self.local_model_path).stem}")
        except Exception as e:
            print(f"[LLM Agent] LLM local indisponible, bascule sur l'analyse déterministe : {type(e).__name__}: {e}")
            result = self._generate_structured_analysis(ctx)
            return result.model_copy(update={"generated_by": "rule_based_fallback"})


# Schéma imposé à la génération du LLM local (mêmes champs que le prompt système)
INVESTIGATION_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "investigation_summary": {"type": "string"},
        "observed_risk_factors": {"type": "array", "items": {"type": "string"}},
        "missing_information": {"type": "array", "items": {"type": "string"}},
        "uncertainty": {"type": "string", "enum": sorted(VALID_UNCERTAINTY)},
        "suggested_review": {"type": "string"},
    },
    "required": ["investigation_summary", "observed_risk_factors", "missing_information",
                 "uncertainty", "suggested_review"],
}

DEFAULT_LOCAL_MODEL_PATH = BASE_DIR / "data" / "llm" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"

# Modèle chargé une seule fois par conteneur Lambda (réutilisé entre invocations « warm »)
_LOCAL_LLM_CACHE: Dict[str, Any] = {}


def _inference_threads() -> int:
    """Nombre de threads de calcul adapté aux vCPU réellement alloués.

    Sur Lambda, os.cpu_count() peut annoncer plus de cœurs que la fonction n'en reçoit
    (1 vCPU par tranche de ~1 769 Mo) : trop de threads se gênent et ralentissent fortement.
    """
    cpus = os.cpu_count() or 2
    lambda_memory = os.environ.get("AWS_LAMBDA_FUNCTION_MEMORY_SIZE")
    if lambda_memory:
        cpus = min(cpus, max(1, int(int(lambda_memory) / 1769)))
    return cpus


def _ensure_local_model(model_path: str) -> str:
    """Retourne un chemin local vers le modèle GGUF, en le téléchargeant si besoin.

    Sur Lambda, le modèle n'est pas dans l'image (lecture de l'image à ~7 Mo/s au démarrage
    à froid, soit ~170 s pour 1 Go). Il est téléchargé une fois par conteneur dans /tmp depuis
    LOCAL_LLM_MODEL_URL (https:// ou s3://), puis vérifié par empreinte SHA-256 si fournie.
    """
    if Path(model_path).is_file():
        return model_path
    url = os.environ.get("LOCAL_LLM_MODEL_URL", "").strip()
    if not url:
        raise FileNotFoundError(f"Modèle LLM local introuvable : {model_path}")

    dest = Path(os.environ.get("LOCAL_LLM_CACHE_DIR", "/tmp/llm")) / Path(url.split("?")[0]).name
    if dest.is_file():
        return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    started = time.perf_counter()
    if url.startswith("s3://"):
        import boto3
        bucket, key = url[5:].split("/", 1)
        boto3.client("s3").download_file(bucket, key, str(partial))
    else:
        import shutil
        import urllib.request
        with urllib.request.urlopen(url, timeout=30) as resp, open(partial, "wb") as out:
            shutil.copyfileobj(resp, out, length=8 * 1024 * 1024)

    expected = os.environ.get("LOCAL_LLM_MODEL_SHA256", "").strip().lower()
    if expected:
        import hashlib
        digest = hashlib.sha256()
        with open(partial, "rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            partial.unlink(missing_ok=True)
            raise ValueError("Empreinte SHA-256 du modèle LLM téléchargé invalide")
    partial.rename(dest)
    print(json.dumps({"event_type": "LOCAL_LLM_DOWNLOADED", "seconds": round(time.perf_counter() - started, 1),
                      "bytes": dest.stat().st_size}))
    return str(dest)


def _load_local_llm(model_path: str) -> Any:
    if model_path not in _LOCAL_LLM_CACHE:
        local_path = _ensure_local_model(model_path)
        from llama_cpp import Llama
        started, threads = time.perf_counter(), _inference_threads()
        _LOCAL_LLM_CACHE[model_path] = Llama(
            model_path=local_path,
            n_ctx=2048,
            n_threads=threads,
            use_mmap=False,  # lecture séquentielle complète en mémoire (plus prévisible sur Lambda)
            verbose=False,
        )
        print(json.dumps({"event_type": "LOCAL_LLM_LOADED", "seconds": round(time.perf_counter() - started, 1),
                          "threads": threads, "cpu_count": os.cpu_count()}))
    return _LOCAL_LLM_CACHE[model_path]


def investigation_from_llm_text(ctx: Dict[str, Any], raw_text: str, generated_by: str) -> LLMInvestigation:
    """Valide strictement la réponse JSON d'un LLM et construit l'investigation."""
    parsed = extract_json_object(raw_text)

    uncertainty = str(parsed["uncertainty"]).upper()
    if uncertainty not in VALID_UNCERTAINTY:
        raise ValueError("Valeur uncertainty invalide dans la réponse LLM")
    factors = parsed["observed_risk_factors"]
    missing = parsed["missing_information"]
    if (not isinstance(factors, list) or not all(isinstance(x, str) for x in factors)
            or not isinstance(missing, list) or not all(isinstance(x, str) for x in missing)):
        raise ValueError("Les champs de facteurs et d'informations manquantes doivent être des listes de texte")

    # La validation Pydantic rejette une sortie incomplète (ex. résumé manquant)
    return LLMInvestigation(
        transaction_id=ctx["transaction_id"],  # jamais repris du modèle : il ne doit rien inventer
        investigation_summary=str(parsed["investigation_summary"]),
        # Dédoublonnage (les petits modèles répètent parfois un facteur), ordre conservé
        observed_risk_factors=list(dict.fromkeys(f.strip() for f in factors if f.strip()))[:20],
        missing_information=list(dict.fromkeys(m.strip() for m in missing if m.strip()))[:20],
        uncertainty=uncertainty,
        suggested_review=str(parsed["suggested_review"]),
        generated_by=generated_by,
    )


if __name__ == "__main__":
    from src.agent.schemas import BehavioralSignals, RiskLevel

    agent = LLMInvestigator(provider="mock")
    tx_dummy = {
        "TransactionID": "TX_TEST_999",
        "TransactionAmt": 1850.0,
        "card4": "mastercard",
        "DeviceInfo": "SM-G960F",
        "P_emaildomain": "mail2world.com",
    }
    detection_dummy = DetectionResult(
        transaction_id="TX_TEST_999",
        model_version="lgb_v20261105",
        fraud_score=0.86,
        risk_level=RiskLevel.HIGH,
        behavioral_signals=BehavioralSignals(
            transactions_last_24h=5,
            avg_amount_historical=120.0,
            amount_ratio_to_avg=15.4,
            is_amount_abnormal=True,
            device_changed=True,
        ),
        top_contributing_factors=["Montant anormal", "Changement device"],
    )

    inv = agent.investigate(tx_dummy, detection_dummy)
    print("\n[LLM Investigation Output]")
    print(inv.model_dump_json(indent=2))
