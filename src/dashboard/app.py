"""Console analyste : supervision de la détection de fraude et revue humaine (F6, F7).

Pages :
- Vue d'ensemble : indicateurs, distribution des scores, dernières transactions
- File d'alertes : sélection d'une alerte, analyse de l'agent LLM, décision de l'analyste
- Transactions : recherche et filtres sur les transactions scorées
- Modèle : performance du classifieur et choix du seuil
- Trafic de test : envoi d'événements dans le flux Kinesis (live) ou le pipeline local

Lancer : streamlit run src/dashboard/app.py   (APP_MODE=live pour lire les tables DynamoDB)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import altair as alt
import pandas as pd
import streamlit as st

from src.agent.schemas import AlertStatus
from src.aws.adapter import CloudStorageAdapter
from src.config import get_config

st.set_page_config(
    page_title="Fraude · console analyste",
    page_icon=":material/shield:",
    layout="wide",
)

CFG = get_config()

RISK_LABELS = {"LOW": "Faible", "INVESTIGATE": "À examiner", "HIGH": "Élevé"}
RISK_COLORS = {"LOW": "green", "INVESTIGATE": "orange", "HIGH": "red"}
RISK_HEX = {"LOW": "#047857", "INVESTIGATE": "#C2410C", "HIGH": "#B91C1C"}
STATUS_LABELS = {
    "PENDING": "À traiter",
    "CONFIRMED_FRAUD": "Fraude confirmée",
    "FALSE_POSITIVE": "Faux positif",
    "ESCALATED": "Escaladée",
    "CLOSED": "Clôturée",
}
STATUS_COLORS = {
    "PENDING": "blue",
    "CONFIRMED_FRAUD": "red",
    "FALSE_POSITIVE": "green",
    "ESCALATED": "orange",
    "CLOSED": "gray",
}
UNCERTAINTY_LABELS = {"LOW": "Faible", "MODERATE": "Modérée", "HIGH": "Élevée"}
DECISION_REASONS = [
    "Le porteur ne reconnaît pas la transaction",
    "Transaction légitime confirmée auprès du porteur",
    "Changement de terminal et montant atypique non justifiés",
    "Achat exceptionnel (voyage, fêtes) : faux positif",
    "Transmission au service anti-fraude de niveau 2",
]


# ------------------------------------------------------------------ données

@st.cache_resource
def get_storage() -> CloudStorageAdapter:
    return CloudStorageAdapter()


@st.cache_data(ttl=20, show_spinner=False)
def load_transactions() -> List[Dict[str, Any]]:
    return get_storage().get_transactions(limit=500)


@st.cache_data(ttl=20, show_spinner=False)
def load_alerts() -> List[Dict[str, Any]]:
    return get_storage().get_alerts()


@st.cache_data(show_spinner=False)
def load_model_metrics() -> Dict[str, Any]:
    path = BASE_DIR / "data" / "reports" / "model_metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def refresh_data() -> None:
    load_transactions.clear()
    load_alerts.clear()


def transactions_frame() -> pd.DataFrame:
    df = pd.DataFrame(load_transactions())
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True).dt.tz_localize(None)
    df["fraud_score"] = df["fraud_score"].astype(float)
    df["amount"] = df["amount"].astype(float)
    df["risque"] = df["risk_level"].map(RISK_LABELS).fillna(df["risk_level"])
    return df


def alerts_frame(alerts: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = [{
        "alert_id": a["alert_id"],
        "transaction": a["transaction_id"],
        "risque": RISK_LABELS.get(a["risk_level"], a["risk_level"]),
        "score": float(a["fraud_score"]),
        "montant": float(a.get("transaction_data", {}).get("amount", 0.0)),
        "statut": STATUS_LABELS.get(a.get("status", ""), a.get("status", "")),
        "créée": pd.to_datetime(a.get("created_at"), errors="coerce"),
        "analyse": source_label((a.get("llm_investigation") or {}).get("generated_by")),
    } for a in alerts]
    return pd.DataFrame(rows)


def source_label(generated_by: str | None) -> str:
    """Nom lisible de la méthode qui a rédigé l'analyse."""
    if not generated_by:
        return "Aucune"
    if generated_by.startswith("local:"):
        return "LLM local (Qwen2.5-1.5B)" if "qwen" in generated_by.lower() else f"LLM local ({generated_by[6:]})"
    if generated_by.startswith("bedrock:"):
        return f"Bedrock ({generated_by[8:]})"
    if generated_by == "rule_based_fallback":
        return "Règles (LLM indisponible)"
    return "Règles déterministes"


def risk_badge(level: str) -> None:
    st.badge(f"Risque {RISK_LABELS.get(level, level).lower()}", color=RISK_COLORS.get(level, "gray"))


def status_badge(status: str) -> None:
    st.badge(STATUS_LABELS.get(status, status), color=STATUS_COLORS.get(status, "gray"))


SCORE_COLUMN = st.column_config.ProgressColumn("Score", format="%.2f", min_value=0.0, max_value=1.0, width="small")
AMOUNT_COLUMN = st.column_config.NumberColumn("Montant", format="$%.2f", width="small")


# ------------------------------------------------------------------ pages

def page_overview() -> None:
    st.title("Vue d'ensemble")
    st.caption("Transactions scorées par le modèle et alertes transmises aux analystes.")

    df = transactions_frame()
    alerts = load_alerts()
    if df.empty:
        st.info("Aucune transaction pour l'instant. Envoyez du trafic depuis la page « Trafic de test ».",
                icon=":material/info:")
        return

    pending = sum(1 for a in alerts if a.get("status") == AlertStatus.PENDING.value)
    high_share = (df["risk_level"] == "HIGH").mean()
    investigations = [a["llm_investigation"] for a in alerts if a.get("llm_investigation")]
    by_llm = sum(1 for i in investigations if str(i.get("generated_by", "")).startswith(("local:", "bedrock:")))

    with st.container(horizontal=True):
        st.metric("Transactions analysées", f"{len(df):,}".replace(",", " "), border=True)
        st.metric("Alertes à traiter", pending, border=True,
                  help="Alertes au statut « À traiter » dans la file analyste")
        st.metric("Part à risque élevé", f"{high_share:.1%}", border=True,
                  help="Score ≥ 0,80")
        st.metric("Analyses rédigées par un LLM", f"{by_llm} / {len(investigations)}", border=True,
                  help="Les autres analyses proviennent des règles de repli")

    left, right = st.columns([3, 2])
    with left:
        with st.container(border=True):
            st.subheader("Distribution des scores")
            hist = alt.Chart(df).mark_bar(color="#64748B").encode(
                x=alt.X("fraud_score:Q", bin=alt.Bin(extent=[0, 1], step=0.05), title="Score de fraude"),
                y=alt.Y("count():Q", title="Transactions"),
                tooltip=[alt.Tooltip("count():Q", title="Transactions")],
            )
            thresholds = pd.DataFrame([
                {"seuil": 0.20, "label": "Investigation (0,20)"},
                {"seuil": 0.80, "label": "Risque élevé (0,80)"},
            ])
            rules = alt.Chart(thresholds).mark_rule(color="#B91C1C", strokeDash=[4, 4]).encode(x="seuil:Q")
            labels = alt.Chart(thresholds).mark_text(align="left", dx=4, dy=-110, color="#B91C1C", fontSize=11) \
                .encode(x="seuil:Q", text="label:N")
            st.altair_chart(hist + rules + labels, height=260,
                            alt="Histogramme des scores de fraude avec les seuils 0,20 et 0,80")
    with right:
        with st.container(border=True):
            st.subheader("Niveaux de risque")
            counts = df["risk_level"].value_counts().reindex(["LOW", "INVESTIGATE", "HIGH"]).fillna(0)
            counts_df = pd.DataFrame({"niveau": [RISK_LABELS[k] for k in counts.index],
                                      "code": counts.index, "transactions": counts.values.astype(int)})
            bars = alt.Chart(counts_df).mark_bar().encode(
                y=alt.Y("niveau:N", sort=list(RISK_LABELS.values()), title=None),
                x=alt.X("transactions:Q", title="Transactions"),
                color=alt.Color("code:N", scale=alt.Scale(domain=list(RISK_HEX), range=list(RISK_HEX.values())),
                                legend=None),
                tooltip=["niveau", "transactions"],
            )
            text = bars.mark_text(align="left", dx=4, color="#334155").encode(text="transactions:Q")
            st.altair_chart(bars + text, height=260, alt="Nombre de transactions par niveau de risque")

    with st.container(border=True):
        st.subheader("Dernières transactions")
        st.dataframe(
            df.sort_values("timestamp", ascending=False).head(12),
            column_order=["timestamp", "transaction_id", "amount", "card_network", "fraud_score", "risque"],
            column_config={
                "timestamp": st.column_config.DatetimeColumn("Reçue", format="D MMM, HH:mm:ss"),
                "transaction_id": "Transaction",
                "amount": AMOUNT_COLUMN,
                "card_network": "Réseau",
                "fraud_score": SCORE_COLUMN,
                "risque": "Risque",
            },
            hide_index=True,
            alt="Douze dernières transactions scorées",
        )


def page_alerts() -> None:
    st.title("File d'alertes")
    st.caption("Sélectionnez une alerte pour lire l'analyse de l'agent et enregistrer votre décision. "
               "Aucune transaction n'est bloquée automatiquement.")

    alerts = load_alerts()
    if not alerts:
        st.info("Aucune alerte pour l'instant.", icon=":material/info:")
        return

    view = st.segmented_control("Statut", ["À traiter", "Traitées", "Toutes"], default="À traiter",
                                label_visibility="collapsed", key="alert_view")
    if view == "À traiter":
        shown = [a for a in alerts if a.get("status") == AlertStatus.PENDING.value]
    elif view == "Traitées":
        shown = [a for a in alerts if a.get("status") != AlertStatus.PENDING.value]
    else:
        shown = alerts
    if not shown:
        st.caption("Aucune alerte dans cette vue.")
        return

    left, right = st.columns([5, 6], gap="medium")
    with left:
        event = st.dataframe(
            alerts_frame(shown),
            column_order=["créée", "transaction", "risque", "score", "montant", "statut"],
            column_config={
                "créée": st.column_config.DatetimeColumn("Créée", format="D MMM, HH:mm"),
                "transaction": "Transaction",
                "risque": "Risque",
                "score": SCORE_COLUMN,
                "montant": AMOUNT_COLUMN,
                "statut": "Statut",
            },
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            height=560,
            key=f"alerts_table_{view}",
            alt="File des alertes",
        )
    rows = event.selection.rows
    alert = shown[rows[0]] if rows else shown[0]

    with right:
        render_alert_detail(alert)


def render_alert_detail(alert: Dict[str, Any]) -> None:
    tx = alert.get("transaction_data", {})
    with st.container(border=True):
        st.subheader(alert["transaction_id"])
        with st.container(horizontal=True):
            risk_badge(alert["risk_level"])
            status_badge(alert.get("status", "PENDING"))
        with st.container(horizontal=True):
            st.metric("Score du modèle", f"{float(alert['fraud_score']):.2f}")
            st.metric("Montant", f"${float(tx.get('amount', 0)):,.2f}")
            st.metric("Réseau", str(tx.get("card4", "—")).title())
            st.metric("Produit", tx.get("product_code") or "—")
        if tx.get("user_or_card_key"):
            st.caption(f"Porteur (pseudonymisé) : `{tx['user_or_card_key']}`")

    inv = alert.get("llm_investigation")
    with st.container(border=True):
        st.subheader("Analyse de l'agent", icon=":material/psychology:")
        if not inv:
            st.caption("Aucune analyse automatique : l'investigation a échoué, revue manuelle complète requise.")
        else:
            st.write(inv.get("investigation_summary", ""))
            factors, missing = st.columns(2)
            with factors:
                st.markdown("**Facteurs observés**")
                for f in inv.get("observed_risk_factors", []) or ["—"]:
                    st.markdown(f"- {f}")
            with missing:
                st.markdown("**Informations manquantes**")
                for m in inv.get("missing_information", []) or ["—"]:
                    st.markdown(f"- {m}")
            st.markdown(f"**Recommandation :** {inv.get('suggested_review', '')}")
            st.caption(
                f"Incertitude : {UNCERTAINTY_LABELS.get(inv.get('uncertainty', ''), inv.get('uncertainty', '—'))}"
                f" · Rédigée par : {source_label(inv.get('generated_by'))}"
                " · Avis consultatif, la décision revient à l'analyste."
            )

    with st.form(key=f"decision_{alert['alert_id']}", border=True):
        st.subheader("Décision de l'analyste", icon=":material/gavel:")
        statuses = [s.value for s in AlertStatus]
        current = alert.get("status", AlertStatus.PENDING.value)
        new_status = st.selectbox("Nouveau statut", statuses, index=statuses.index(current),
                                  format_func=lambda s: STATUS_LABELS.get(s, s))
        reason = st.selectbox("Motif", DECISION_REASONS)
        note = st.text_area("Note pour le journal d'audit", value=alert.get("analyst_note") or "", height=80)
        if st.form_submit_button("Enregistrer la décision", type="primary"):
            ok = get_storage().update_analyst_decision(
                alert_id=alert["alert_id"], new_status=AlertStatus(new_status),
                analyst_decision=reason, analyst_note=note,
            )
            if ok:
                refresh_data()
                st.toast("Décision enregistrée dans le journal d'audit", icon=":material/check_circle:")
                time.sleep(0.6)
                st.rerun()
            else:
                st.error("Alerte introuvable : elle a peut-être été supprimée.", icon=":material/error:")
    if alert.get("analyst_decision"):
        st.caption(f"Dernière décision : {alert['analyst_decision']} · {alert.get('updated_at', '')[:16].replace('T', ' ')}")


def page_transactions() -> None:
    st.title("Transactions")
    st.caption("Toutes les transactions scorées, les plus récentes en premier.")

    df = transactions_frame()
    if df.empty:
        st.info("Aucune transaction pour l'instant.", icon=":material/info:")
        return

    with st.container(horizontal=True, vertical_alignment="bottom"):
        risks = st.pills("Risque", list(RISK_LABELS.values()), selection_mode="multi",
                         default=list(RISK_LABELS.values()))
        networks = sorted(df["card_network"].dropna().unique().tolist())
        chosen_networks = st.multiselect("Réseau", networks, default=networks)
        search = st.text_input("Rechercher un identifiant", placeholder="TX_…")

    filtered = df[df["risque"].isin(risks) & df["card_network"].isin(chosen_networks)]
    if search:
        filtered = filtered[filtered["transaction_id"].str.contains(search, case=False, regex=False)]

    st.caption(f"{len(filtered)} transaction(s)")
    st.dataframe(
        filtered.sort_values("timestamp", ascending=False),
        column_order=["timestamp", "transaction_id", "amount", "card_network", "fraud_score", "risque", "factors"],
        column_config={
            "timestamp": st.column_config.DatetimeColumn("Reçue", format="D MMM, HH:mm:ss"),
            "transaction_id": "Transaction",
            "amount": AMOUNT_COLUMN,
            "card_network": "Réseau",
            "fraud_score": SCORE_COLUMN,
            "risque": "Risque",
            "factors": st.column_config.ListColumn("Facteurs relevés", width="large"),
        },
        hide_index=True,
        height=600,
        alt="Transactions scorées filtrées",
    )


def page_model() -> None:
    st.title("Modèle de détection")
    meta = load_model_metrics()
    if not meta:
        st.warning("Aucune métrique : lancez l'entraînement (python src/models/train.py).", icon=":material/warning:")
        return

    ev = meta.get("evaluation", {})
    st.caption(
        f"Version `{meta.get('model_version')}` · entraîné le {str(meta.get('trained_at', ''))[:10]} · "
        f"{meta.get('train_samples', 0):,} transactions d'entraînement, "
        f"{meta.get('val_samples', 0):,} de validation · {meta.get('features_count')} variables".replace(",", " ")
    )
    t20, t35 = ev.get("threshold_0_20", {}), ev.get("threshold_0_35", {})
    with st.container(horizontal=True):
        st.metric("ROC-AUC", f"{ev.get('roc_auc', 0):.3f}", border=True, help="Objectif > 0,93")
        st.metric("PR-AUC", f"{ev.get('pr_auc', 0):.3f}", border=True,
                  help="Précision moyenne ; métrique de référence pour ~2,6 % de fraudes. Objectif > 0,70")
        st.metric("Rappel au seuil 0,20", f"{float(t20.get('recall', 0)):.1%}", border=True,
                  help="Part des fraudes interceptées au seuil d'investigation. Objectif > 70 %")
        st.metric("F1 au seuil 0,35", f"{float(t35.get('f1_score', 0)):.3f}", border=True, help="Objectif > 0,70")

    left, right = st.columns([3, 2])
    with left:
        with st.container(border=True):
            st.subheader("Choix du seuil")
            st.caption("Une fraude manquée coûte bien plus qu'une vérification inutile : le seuil d'alerte est "
                       "fixé à 0,20, qui intercepte 72 % des fraudes.")
            rows = []
            for v in ev.get("threshold_evaluations", {}).values():
                cm = v.get("confusion_matrix", {})
                rows.append({"Seuil": v["threshold"], "Rappel": v["recall"], "Précision": v["precision"],
                             "F1": v["f1_score"], "Fraudes détectées": cm.get("tp"),
                             "Fraudes manquées": cm.get("fn"), "Fausses alertes": cm.get("fp")})
            st.dataframe(
                pd.DataFrame(rows),
                column_config={
                    "Seuil": st.column_config.NumberColumn(format="%.2f"),
                    "Rappel": st.column_config.NumberColumn(format="percent"),
                    "Précision": st.column_config.NumberColumn(format="percent"),
                    "F1": st.column_config.NumberColumn(format="%.3f"),
                },
                hide_index=True,
                alt="Rappel, précision et erreurs selon le seuil de décision",
            )
    with right:
        with st.container(border=True):
            st.subheader("Variables les plus utilisées")
            feats = pd.DataFrame(meta.get("top_features", [])[:12])
            if not feats.empty:
                chart = alt.Chart(feats).mark_bar(color="#1E3A8A").encode(
                    y=alt.Y("feature:N", sort="-x", title=None),
                    x=alt.X("importance:Q", title="Nombre de divisions"),
                    tooltip=["feature", "importance"],
                )
                st.altair_chart(chart, height=320, alt="Douze variables les plus utilisées par le modèle")


def page_traffic() -> None:
    st.title("Trafic de test")
    if CFG.is_live:
        st.caption(f"Les événements sont envoyés dans le flux Kinesis `{CFG.kinesis_stream}` et suivent le "
                   "pipeline AWS complet. Les alertes apparaissent après 30 à 60 secondes.")
        with st.form("traffic", border=True):
            count = st.slider("Transactions", 5, 50, 10)
            fraud_ratio = st.slider("Part de fraudes", 0.0, 1.0, 0.3, step=0.1)
            invalid = st.number_input("Événements invalides (testent la file de rejet)", 0, 5, 1)
            attacks = st.number_input("Scénarios « carte compromise » (5 transactions chacun)", 0, 3, 1)
            if st.form_submit_button("Envoyer dans Kinesis", type="primary", icon=":material/send:"):
                sent = send_to_kinesis(count, fraud_ratio, int(invalid), int(attacks))
                st.success(f"{sent} événements envoyés. Actualisez la file d'alertes dans une minute.",
                           icon=":material/check_circle:")
    else:
        st.caption("Mode local : les événements passent par le pipeline en mémoire et le stockage fichier.")
        with st.container(horizontal=True):
            for label, scenario, icon in [
                ("Transaction normale", "random", ":material/check:"),
                ("Montant anormal", "high_amount", ":material/trending_up:"),
                ("Fraude du jeu de données", "fraud_burst", ":material/report:"),
            ]:
                if st.button(label, icon=icon):
                    from src.aws.orchestration import FraudDetectionPipeline
                    from src.stream.generator import TransactionStreamGenerator
                    tx = TransactionStreamGenerator().generate_event(scenario=scenario)
                    res = FraudDetectionPipeline().process_transaction(tx)
                    refresh_data()
                    st.toast(f"{res['transaction_id']} : score {res['fraud_score']:.2f} "
                             f"({RISK_LABELS.get(res['risk_level'], res['risk_level'])})")


def send_to_kinesis(count: int, fraud_ratio: float, invalid: int, attacks: int) -> int:
    import boto3
    from src.stream.kinesis_producer import build_events, to_json_safe

    kinesis = boto3.client("kinesis", region_name=CFG.aws_region)
    sent = 0
    with st.spinner("Envoi en cours…"):
        for evt in build_events(count, fraud_ratio, invalid, attacks):
            payload = to_json_safe(evt)
            kinesis.put_record(
                StreamName=CFG.kinesis_stream,
                Data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                PartitionKey=str(payload.get("user_or_card_key") or payload.get("TransactionID") or "unknown"),
            )
            sent += 1
    return sent


# ------------------------------------------------------------------ navigation

with st.sidebar:
    st.markdown("**Détection de fraude**")
    st.caption(f"{'AWS · ' + CFG.aws_region if CFG.is_live else 'Mode local'} · prototype académique")
    if st.button("Actualiser les données", icon=":material/refresh:", width="stretch"):
        refresh_data()
        st.rerun()

page = st.navigation(
    [
        st.Page(page_overview, title="Vue d'ensemble", icon=":material/dashboard:", url_path="overview", default=True),
        st.Page(page_alerts, title="File d'alertes", icon=":material/notifications:", url_path="alerts"),
        st.Page(page_transactions, title="Transactions", icon=":material/receipt_long:", url_path="transactions"),
        st.Page(page_model, title="Modèle", icon=":material/query_stats:", url_path="model"),
        st.Page(page_traffic, title="Trafic de test", icon=":material/send:", url_path="traffic"),
    ],
)
page.run()
