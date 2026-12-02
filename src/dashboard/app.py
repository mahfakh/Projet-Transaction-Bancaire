"""Console analyste : supervision de la détection de fraude et revue humaine (F6, F7).

Pages :
- Vue d'ensemble : indicateurs, distribution des scores, dernières transactions
- File d'alertes : sélection d'une alerte, analyse de l'agent LLM, décision de l'analyste
- Transactions : recherche et filtres sur les transactions scorées
- Événements rejetés : revue humaine en lecture seule de la DLQ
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

from src.agent.llm_investigator import LLMInvestigator, is_local_llm_available
from src.agent.schemas import AlertStatus
from src.aws.adapter import CloudStorageAdapter
from src.aws.notifications import (
    build_analyst_alert_email,
    build_cardholder_verification_email,
    get_audit_logs,
    get_sent_emails,
    send_notification_email,
)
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


@st.cache_data(ttl=10, show_spinner=False)
def load_rejected_events() -> List[Dict[str, Any]]:
    from src.aws.dlq import get_rejected_events
    return get_rejected_events(limit=10)


@st.cache_data(ttl=10, show_spinner=False)
def load_sent_emails() -> List[Dict[str, Any]]:
    return get_sent_emails(limit=50)


@st.cache_data(ttl=10, show_spinner=False)
def load_audit_logs() -> List[Dict[str, Any]]:
    return get_audit_logs(limit=100)


@st.cache_data(show_spinner=False)
def load_model_metrics() -> Dict[str, Any]:
    path = BASE_DIR / "data" / "reports" / "model_metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def refresh_data() -> None:
    load_transactions.clear()
    load_alerts.clear()
    load_rejected_events.clear()
    load_sent_emails.clear()
    load_audit_logs.clear()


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
    st.caption("Sélectionnez une alerte pour lire l'analyse de l'agent, dialoguer avec lui et enregistrer votre décision. "
               "Aucune transaction n'est bloquée automatiquement.")

    alerts = load_alerts()
    if not alerts:
        st.info("Aucune alerte pour l'instant.", icon=":material/info:")
        return

    tab_queue, tab_investigations = st.tabs(["File de revue", "Synthèse des investigations LLM"])

    with tab_queue:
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
        else:
            left, right = st.columns([5, 6], gap="medium")
            with left:
                event = st.dataframe(
                    alerts_frame(shown),
                    column_order=["créée", "transaction", "risque", "score", "montant", "statut", "analyse"],
                    column_config={
                        "créée": st.column_config.DatetimeColumn("Créée", format="D MMM, HH:mm"),
                        "transaction": "Transaction",
                        "risque": "Risque",
                        "score": SCORE_COLUMN,
                        "montant": AMOUNT_COLUMN,
                        "statut": "Statut",
                        "analyse": "Analyse",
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

    with tab_investigations:
        investigated = [a for a in alerts if a.get("llm_investigation")]
        if not investigated:
            st.info("Aucune investigation LLM enregistrée pour le moment.", icon=":material/info:")
        else:
            st.caption(f"{len(investigated)} alerte(s) avec analyse structurée")
            for idx, a in enumerate(investigated[:15]):
                inv = a["llm_investigation"]
                title = (
                    f"{a['transaction_id']} · Score {float(a['fraud_score']):.2f} · "
                    f"{RISK_LABELS.get(a['risk_level'], a['risk_level'])} · "
                    f"{source_label(inv.get('generated_by'))}"
                )
                with st.expander(title, expanded=idx == 0):
                    st.write(inv.get("investigation_summary", ""))
                    st.markdown(f"**Incertitude :** {UNCERTAINTY_LABELS.get(inv.get('uncertainty', ''), inv.get('uncertainty', '—'))}")
                    st.markdown(f"**Recommandation :** {inv.get('suggested_review', '')}")
                    st.caption(inv.get("disclaimer", ""))


def _provider_label(provider: str, local_ready: bool, local_reason: str) -> str:
    if provider == "local":
        return "LLM local (Qwen2.5-1.5B)" if local_ready else f"LLM local (repli : {local_reason})"
    if provider == "bedrock":
        return f"AWS Bedrock ({CFG.bedrock_model_id})"
    return "Règles déterministes (instantané)"


def render_alert_detail(alert: Dict[str, Any]) -> None:
    alert_id = alert["alert_id"]
    tx = alert.get("transaction_data", {})
    signals = (alert.get("detection_result") or {}).get("behavioral_signals") or {}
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
        meta_parts = []
        if tx.get("user_or_card_key"):
            meta_parts.append(f"Porteur : `{tx['user_or_card_key']}`")
        if signals:
            meta_parts.append(f"Tx 24h : {signals.get('transactions_last_24h', 1)}")
            meta_parts.append(f"Moy. historique : ${float(signals.get('avg_amount_historical', 0)):,.2f}")
            if signals.get("device_changed"):
                meta_parts.append("Changement d'équipement")
        if meta_parts:
            st.caption(" · ".join(meta_parts))

    inv = alert.get("llm_investigation")
    local_ready, local_reason = is_local_llm_available()
    provider_options = ["mock", "local", "bedrock"]
    default_idx = provider_options.index(CFG.llm_provider) if CFG.llm_provider in provider_options else 0

    with st.container(border=True):
        st.subheader("Analyse de l'agent", icon=":material/psychology:")
        with st.container(horizontal=True, vertical_alignment="bottom"):
            provider_choice = st.selectbox(
                "Moteur d'analyse",
                provider_options,
                index=default_idx,
                format_func=_provider_label,
                key=f"inv_provider_{alert_id}",
            )
            btn_label = "Lancer l'investigation" if not inv else "Relancer l'analyse"
            btn_icon = ":material/play_arrow:" if not inv else ":material/refresh:"
            btn_type = "primary" if not inv else "secondary"
            run_clicked = st.button(btn_label, icon=btn_icon, type=btn_type, key=f"run_inv_{alert_id}")

        notice = st.session_state.pop("last_inv_notice", None)
        if notice and notice.get("alert_id") == alert_id:
            if notice.get("error"):
                st.warning(
                    f"Fournisseur « {notice['provider']} » indisponible ({notice['error']}) — "
                    "repli déterministe appliqué.",
                    icon=":material/warning:",
                )
            else:
                st.success(f"Analyse mise à jour ({source_label(notice.get('generated_by'))}).",
                           icon=":material/check_circle:")

        if run_clicked:
            with st.spinner("Investigation en cours…"):
                agent = LLMInvestigator(provider=provider_choice)
                new_inv = agent.investigate_alert(alert)
                ok = get_storage().update_alert_investigation(alert_id, new_inv)
            if ok:
                st.session_state["last_inv_notice"] = {
                    "alert_id": alert_id,
                    "provider": provider_choice,
                    "generated_by": new_inv.generated_by,
                    "error": agent.last_error,
                }
                refresh_data()
                st.rerun()
            else:
                st.error("Alerte introuvable : impossible d'enregistrer l'analyse.", icon=":material/error:")

        if not inv:
            st.info(
                "Aucune analyse disponible pour cette alerte. Cliquez sur « Lancer l'investigation » ci-dessus.",
                icon=":material/info:",
            )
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

    with st.container(border=True):
        st.subheader("Assistant interactif", icon=":material/chat:")
        st.caption("Interrogez l'agent sur cette alerte (données pseudonymisées, score ML immuable, aucun blocage).")
        chats: Dict[str, List[Dict[str, Any]]] = st.session_state.setdefault("alert_chats", {})
        history = chats.setdefault(alert_id, [])

        quick_question: str | None = None
        with st.container(horizontal=True):
            for label, prompt_text in [
                ("Pourquoi ce score ?", "Pourquoi cette transaction a-t-elle reçu ce score et ce niveau de risque ?"),
                ("Vérifications à faire", "Quelles vérifications concrètes dois-je effectuer avant de décider ?"),
                ("Message client", "Propose un court message de vérification à envoyer au porteur."),
            ]:
                if st.button(label, key=f"quick_{alert_id}_{label}"):
                    quick_question = prompt_text
            if history and st.button("Effacer", icon=":material/delete:", key=f"clear_chat_{alert_id}"):
                chats[alert_id] = []
                st.rerun()

        for msg in history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    caption = source_label(msg.get("generated_by"))
                    if msg.get("fallback_reason"):
                        caption += f" · repli ({msg['fallback_reason']})"
                    st.caption(caption)

        with st.form(key=f"chat_form_{alert_id}", clear_on_submit=True):
            user_question = st.text_input(
                "Question sur cette alerte",
                placeholder="Ex. : Quel est l'écart avec l'historique du porteur ?",
                label_visibility="collapsed",
            )
            asked = st.form_submit_button("Poser la question", icon=":material/send:")

        final_question = quick_question or (user_question.strip() if asked and user_question.strip() else None)
        if final_question:
            with st.spinner("L'agent prépare sa réponse…"):
                agent = LLMInvestigator(provider=provider_choice)
                reply = agent.answer_alert_question(alert, final_question, history=history)
            history.append({"role": "user", "content": final_question})
            history.append({
                "role": "assistant",
                "content": reply["answer"],
                "generated_by": reply.get("generated_by"),
                "fallback_reason": reply.get("fallback_reason"),
            })
            st.rerun()

    with st.expander("Notifier par e-mail (SNS / SMTP / simulation)", icon=":material/mail:"):
        tpl = st.radio(
            "Modèle de message",
            ["analyst_alert", "cardholder_check"],
            horizontal=True,
            format_func=lambda t: "Alerte analyste / niveau 2" if t == "analyst_alert" else "Vérification porteur (client)",
            key=f"mail_tpl_{alert_id}",
        )
        default_subj, default_body = (
            build_analyst_alert_email(alert)
            if tpl == "analyst_alert"
            else build_cardholder_verification_email(alert)
        )
        with st.form(key=f"email_form_{alert_id}_{tpl}"):
            channel = st.selectbox(
                "Canal d'envoi",
                ["local", "sns", "smtp"],
                format_func=lambda c: {
                    "local": "Boîte d'envoi locale (simulation)",
                    "sns": "AWS SNS (Topic configuré)",
                    "smtp": "E-mail SMTP réel",
                }[c],
            )
            recipient = st.text_input(
                "Destinataire",
                value=CFG.alert_email or "",
                placeholder="analyste@banque.local (ou porteur)",
            )
            subject = st.text_input("Objet", value=default_subj)
            body = st.text_area("Message", value=default_body, height=160)
            if st.form_submit_button("Envoyer la notification", icon=":material/send:"):
                try:
                    rec = send_notification_email(
                        subject=subject,
                        body=body,
                        channel=channel,
                        recipient=recipient,
                        alert_id=alert_id,
                        transaction_id=alert["transaction_id"],
                        template_type=tpl,
                    )
                    refresh_data()
                    st.toast(f"Notification enregistrée ({rec['status']})", icon=":material/mark_email_read:")
                    st.success(f"E-mail traité via `{rec['channel']}` → `{rec['recipient']}`.", icon=":material/check_circle:")
                except Exception as exc:
                    st.error(f"Échec de l'envoi : {exc}", icon=":material/error:")

    with st.form(key=f"decision_{alert_id}", border=True):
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
        height=460,
        alt="Transactions scorées filtrées",
    )

    tx_ids = filtered.sort_values("timestamp", ascending=False)["transaction_id"].tolist()
    if tx_ids:
        with st.expander("Inspecter une transaction (détail JSON)", icon=":material/code:"):
            chosen_tx_id = st.selectbox("Transaction à inspecter", tx_ids, key="tx_inspect_id")
            raw_tx = next((t for t in load_transactions() if t.get("transaction_id") == chosen_tx_id), None)
            if raw_tx:
                st.json(raw_tx, expanded=True)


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

    with st.container(border=True):
        st.subheader("Comparatif des cibles expérimentales")
        roc_v = float(ev.get("roc_auc", 0))
        pr_v = float(ev.get("pr_auc", 0))
        rec_v = float(t20.get("recall", 0))
        f1_v = float(t35.get("f1_score", 0))
        targets_df = pd.DataFrame([
            {"Métrique": "ROC-AUC", "Cible": "> 0,93", "Valeur obtenue": f"{roc_v:.4f}",
             "Statut": "Atteint" if roc_v > 0.93 else "À améliorer"},
            {"Métrique": "PR-AUC (Average Precision)", "Cible": "> 0,70", "Valeur obtenue": f"{pr_v:.4f}",
             "Statut": "Atteint" if pr_v > 0.70 else "À améliorer"},
            {"Métrique": "Rappel (seuil d'alerte 0,20)", "Cible": "> 70 %", "Valeur obtenue": f"{rec_v:.1%}",
             "Statut": "Atteint" if rec_v > 0.70 else "À améliorer"},
            {"Métrique": "F1-Score (seuil 0,35)", "Cible": "> 0,70", "Valeur obtenue": f"{f1_v:.4f}",
             "Statut": "Atteint" if f1_v > 0.70 else "À améliorer"},
        ])
        st.dataframe(targets_df, hide_index=True, alt="Comparatif des cibles expérimentales")


def page_traffic() -> None:
    st.title("Trafic de test")
    if CFG.is_live:
        st.caption(f"Les événements sont envoyés dans le flux Kinesis `{CFG.kinesis_stream}` et suivent le "
                   "pipeline AWS complet. Les alertes apparaissent après 30 à 60 secondes.")
        with st.container(border=True):
            st.subheader("Tester une investigation")
            st.caption(
                "Envoie cinq transactions synthétiques rapprochées pour une même carte, avec un montant "
                "qui augmente et un changement de terminal. Le signal comportemental doit créer une alerte "
                "INVESTIGATE même si le score ML seul est faible."
            )
            if st.button("Envoyer le scénario suspect de démonstration", type="secondary"):
                sent = send_to_kinesis(count=0, fraud_ratio=0.0, invalid=0, attacks=1)
                st.success(f"{sent} transactions synthétiques envoyées. Consultez la file d'alertes dans une minute.")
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
        auto_investigate = st.toggle(
            "Générer l'analyse de l'agent automatiquement lors de l'ingestion",
            value=CFG.auto_investigate,
            help="Désactivez pour créer l'alerte immédiatement et lancer l'investigation à la demande dans « File d'alertes ».",
        )
        with st.container(horizontal=True):
            for label, scenario, icon in [
                ("Transaction normale", "random", ":material/check:"),
                ("Montant anormal", "high_amount", ":material/trending_up:"),
                ("Fraude du jeu de données", "fraud_burst", ":material/report:"),
                ("Événement corrompu (DLQ)", "invalid_event", ":material/error:"),
            ]:
                if st.button(label, icon=icon):
                    from src.aws.orchestration import FraudDetectionPipeline
                    from src.stream.generator import TransactionStreamGenerator
                    tx = TransactionStreamGenerator().generate_event(scenario=scenario)
                    if tx is None and scenario == "invalid_event":
                        load_rejected_events.clear()
                        st.toast("Événement rejeté : consultez Rejets · revue DLQ.", icon=":material/inbox:")
                        continue
                    res = FraudDetectionPipeline().process_transaction(tx, auto_investigate=auto_investigate)
                    refresh_data()
                    st.toast(f"{res['transaction_id']} : score {res['fraud_score']:.2f} "
                             f"({RISK_LABELS.get(res['risk_level'], res['risk_level'])})")

        recent = transactions_frame()
        if not recent.empty:
            with st.container(border=True):
                st.subheader("Dernières transactions enregistrées")
                st.dataframe(
                    recent.sort_values("timestamp", ascending=False).head(10),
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
                    alt="Dernières transactions injectées",
                )


def page_notifications() -> None:
    st.title("Notifications · AWS SNS & audit")
    st.caption(
        "Gestion des abonnements AWS SNS, envoi des notifications d'alerte et consultation du journal d'audit."
    )

    emails = load_sent_emails()
    audit_entries = load_audit_logs()
    sns_subs: List[Dict[str, str]] = []
    sns_err: str | None = None
    if CFG.sns_topic_arn:
        try:
            sns_subs = load_sns_subscriptions()
        except Exception as exc:
            sns_err = str(exc)

    confirmed_subs = sum(1 for s in sns_subs if s.get("status") == "Confirmé")
    sns_sent = sum(1 for e in emails if e.get("channel") == "sns")

    with st.container(horizontal=True):
        st.metric("Notifications envoyées", len(emails), border=True)
        st.metric("Envois AWS SNS", sns_sent, border=True)
        st.metric("Abonnés SNS confirmés", confirmed_subs, border=True)
        st.metric("Entrées d'audit", len(audit_entries), border=True)

    sns_state = f"SNS actif (`{CFG.sns_topic_arn.split(':')[-1]}`)" if CFG.sns_topic_arn else "SNS non configuré (`SNS_TOPIC_ARN`)"
    st.caption(f"{sns_state} · E-mail par défaut : `{CFG.alert_email or 'non défini'}`")

    tab_mail, tab_subs, tab_audit = st.tabs(["Envoi SNS & historique", "Abonnements SNS", "Journal d'audit"])

    with tab_mail:
        with st.expander("Composer une notification SNS", icon=":material/edit_note:", expanded=not emails):
            alerts = load_alerts()
            alert_map = {f"{a['transaction_id']} ({RISK_LABELS.get(a['risk_level'], a['risk_level'])})": a for a in alerts}
            choices = ["Message libre"] + list(alert_map.keys())
            chosen_label = st.selectbox("Pré-remplir depuis une alerte", choices, key="notif_alert_pick")
            if chosen_label == "Message libre":
                init_subject, init_body = "", ""
                linked_alert_id, linked_tx_id = None, None
            else:
                picked = alert_map[chosen_label]
                init_subject, init_body = build_analyst_alert_email(picked)
                linked_alert_id, linked_tx_id = picked.get("alert_id"), picked.get("transaction_id")

            channels = (["sns"] if CFG.sns_topic_arn else []) + ["local"] + (["smtp"] if CFG.smtp_host else [])
            channel_labels = {
                "sns": f"AWS SNS ({CFG.sns_topic_arn.split(':')[-1]})" if CFG.sns_topic_arn else "AWS SNS",
                "local": "Simulation locale (boîte d'envoi)",
                "smtp": f"SMTP ({CFG.smtp_host})",
            }
            with st.form("compose_email_form"):
                channel = st.selectbox("Canal d'envoi", channels, format_func=lambda c: channel_labels[c])
                recipient = CFG.alert_email or ""
                if channel != "sns":
                    recipient = st.text_input(
                        "Destinataire",
                        value=CFG.alert_email or "",
                        placeholder="analyste@banque.local",
                    )
                subject = st.text_input("Objet", value=init_subject, placeholder="[Alerte Fraude] ...")
                body = st.text_area("Message", value=init_body, height=150)
                if st.form_submit_button("Envoyer la notification", type="primary", icon=":material/send:"):
                    try:
                        rec = send_notification_email(
                            subject=subject,
                            body=body,
                            channel=channel,
                            recipient=recipient,
                            alert_id=linked_alert_id,
                            transaction_id=linked_tx_id,
                            template_type="manual" if linked_alert_id is None else "analyst_alert",
                        )
                        refresh_data()
                        st.toast(f"Notification enregistrée ({rec['status']})", icon=":material/mark_email_read:")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Échec de l'envoi : {exc}", icon=":material/error:")

        if not emails:
            st.info("Aucune notification envoyée pour l'instant.", icon=":material/inbox:")
        else:
            for idx, mail in enumerate(emails):
                header = (
                    f"{mail.get('subject', 'Sans objet')} · {mail.get('channel', '').upper()} "
                    f"({mail.get('status', '')}) · {str(mail.get('sent_at', ''))[:16].replace('T', ' ')}"
                )
                with st.expander(header, expanded=idx == 0):
                    st.caption(
                        f"Destinataire : `{mail.get('recipient', '—')}` · "
                        f"Alerte : `{mail.get('alert_id') or '—'}` · "
                        f"Réf : `{mail.get('provider_ref') or '—'}`"
                    )
                    st.text(mail.get("body", ""))

    with tab_subs:
        if not CFG.sns_topic_arn:
            st.warning("Définissez `SNS_TOPIC_ARN` pour gérer les abonnements AWS SNS.", icon=":material/warning:")
        else:
            if sns_err:
                st.warning(f"Lecture des abonnés SNS impossible : {sns_err}", icon=":material/warning:")
            elif not sns_subs:
                st.info("Aucun abonné SNS pour l'instant. Ajoutez votre adresse e-mail ci-dessous.", icon=":material/mail:")
            else:
                st.dataframe(pd.DataFrame(sns_subs), hide_index=True, alt="Abonnés actuels du topic SNS")

            with st.form("sns_subscribe_form"):
                sub_email = st.text_input("Abonner une adresse e-mail au topic SNS", placeholder="votre.email@exemple.com")
                c1, c2 = st.columns([1, 1])
                do_sub = c1.form_submit_button("Abonner via AWS SNS", type="primary", icon=":material/person_add:")
                do_ref = c2.form_submit_button("Actualiser les abonnés", icon=":material/refresh:")
                if do_sub:
                    try:
                        res = subscribe_email_to_sns(sub_email)
                        refresh_data()
                        st.success(
                            f"Demande envoyée pour `{res['email']}`. Cliquez sur le lien de confirmation reçu par e-mail.",
                            icon=":material/check_circle:",
                        )
                    except Exception as exc:
                        st.error(f"Échec de l'abonnement SNS : {exc}", icon=":material/error:")
                elif do_ref:
                    load_sns_subscriptions.clear()
                    st.rerun()

    with tab_audit:
        combined_audit = list(audit_entries)
        if not combined_audit:
            for a in load_alerts():
                if a.get("analyst_decision"):
                    combined_audit.append({
                        "audit_timestamp": a.get("updated_at", ""),
                        "event_type": "ANALYST_REVIEW_DECISION",
                        "alert_id": a.get("alert_id"),
                        "new_status": a.get("status"),
                        "decision": a.get("analyst_decision"),
                        "analyst_note": a.get("analyst_note"),
                    })
        if not combined_audit:
            st.info("Aucune entrée dans le journal d'audit.", icon=":material/history:")
        else:
            df_audit = pd.DataFrame(combined_audit)
            types = sorted(df_audit["event_type"].dropna().unique().tolist()) if "event_type" in df_audit else []
            chosen_types = st.multiselect("Filtrer par type d'événement", types, default=types)
            filtered_audit = df_audit[df_audit["event_type"].isin(chosen_types)] if types else df_audit
            st.dataframe(filtered_audit, hide_index=True, height=480, alt="Journal d'audit des actions analystes et LLM")


def page_rejected_events() -> None:
    st.title("Événements corrompus · revue analyste")
    st.caption(
        "Les événements rejetés par la validation sont conservés dans la DLQ. Cette page permet à "
        "l'analyste de consulter la raison et le contenu reçu. Elle ne supprime ni ne rejoue les messages."
    )
    if CFG.is_live and not CFG.dlq_url:
        st.warning(
            "La file AWS n'est pas configurée pour cette console. Définissez DLQ_URL avec l'URL de la "
            "file SQS, puis accordez au rôle de la console sqs:ReceiveMessage sur cette file."
        )
        return

    if st.button("Actualiser les événements rejetés", icon=":material/refresh:"):
        load_rejected_events.clear()
    try:
        rejected = load_rejected_events()
    except Exception as exc:
        st.error(f"Lecture de la DLQ impossible : {exc}", icon=":material/error:")
        return

    st.metric("Événements à examiner", len(rejected))
    if not rejected:
        st.info("Aucun événement rejeté à examiner.", icon=":material/inbox:")
        return

    for index, event in enumerate(rejected):
        reason = str(event.get("reason") or "Motif de rejet non renseigné")
        rejected_at = str(event.get("rejected_at") or "Horodatage indisponible")
        source = event.get("source")
        if not isinstance(source, dict):
            source = {}
        message_id = str(event.get("message_id") or source.get("sequence_number") or f"Rejet {index + 1}")
        with st.expander(f"{reason} · {rejected_at} · {message_id}", expanded=index == 0):
            if source:
                st.caption(
                    f"Séquence Kinesis : {source.get('sequence_number', '—')} · "
                    f"Clé de partition : {source.get('partition_key', '—')} · "
                    f"Lectures SQS : {event.get('receive_count', '—')}"
                )
            st.markdown("**Charge reçue (payload brut)**")
            st.json(event.get("raw_payload", event), expanded=True)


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
    st.info(
        "Prototype académique de démonstration : aucun blocage bancaire automatique réel.",
        icon=":material/shield:",
    )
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
        st.Page(page_notifications, title="Notifications & Audit", icon=":material/mail:", url_path="notifications"),
        st.Page(page_rejected_events, title="Rejets · revue DLQ", icon=":material/report:", url_path="rejected-events"),
    ],
)
page.run()
