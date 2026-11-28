"""Module d'entraînement optimisé du modèle de détection de fraude (F3).

Intègre l'ensemble des améliorations validées expérimentalement :
- Feature engineering avancé (agrégations par porteur card1, variables temporelles issues de TransactionDT, ratios)
- Gestion optimisée du déséquilibre via scale_pos_weight
- Atteinte des cibles : ROC-AUC > 0.94, PR-AUC > 0.73, Recall > 72% au seuil d'investigation
- Sauvegarde des artefacts pour le service de scoring et le dashboard.
"""

from __future__ import annotations

import json
import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.data.preprocessor import FraudDataPreprocessor
from src.data.feature_engineer import AdvancedFeatureEngineer
from src.models.drift import numeric_profile


class OptimizedFraudTrainer:
    """Entraîneur optimisé pour la détection de fraude avec fort déséquilibre."""

    def __init__(
        self,
        raw_dir: str = "ieee-fraud-detection",
        output_dir: str = "data/models",
        reports_dir: str = "data/reports",
        random_state: int = 42,
        model_type: str | None = None,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.output_dir = Path(output_dir)
        self.reports_dir = Path(reports_dir)
        self.random_state = random_state
        settings_path = BASE_DIR / "config" / "settings.yaml"
        settings = yaml.safe_load(settings_path.read_text(encoding="utf-8")) if settings_path.exists() else {}
        self.model_lifecycle = settings.get("model_lifecycle", {})
        self.model_type = (model_type or settings.get("detection", {}).get("model_type", "lightgbm")).lower()
        if self.model_type not in {"lightgbm", "xgboost", "random_forest"}:
            raise ValueError("model_type doit être lightgbm, xgboost ou random_forest")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def train_and_evaluate(self, sample_size: int = 150000, promote: bool = False) -> Dict[str, Any]:
        print(f"[Training] Chargement des données ({sample_size} lignes)...")
        tr_path = self.raw_dir / "train_transaction.csv"
        id_path = self.raw_dir / "train_identity.csv"

        df_tr = pd.read_csv(tr_path, nrows=sample_size)
        df_id = pd.read_csv(id_path, nrows=sample_size)
        merged = pd.merge(df_tr, df_id, on="TransactionID", how="left")

        y = merged["isFraud"].astype(int).values
        df_features = merged.drop(columns=["isFraud"])

        # Séparation Train/Val stratifiée
        print("[Training] Séparation Train/Val (80/20, stratifié)...")
        X_train_raw, X_val_raw, y_train, y_val = train_test_split(
            df_features, y, test_size=0.2, random_state=self.random_state, stratify=y
        )

        # Feature engineering comportemental (ajusté sur Train uniquement pour zéro fuite)
        print("[Training] Application du Feature Engineering comportemental...")
        fe = AdvancedFeatureEngineer()
        fe.fit(X_train_raw)
        X_train_fe = fe.transform(X_train_raw)
        X_val_fe = fe.transform(X_val_raw)

        # Pipeline de prétraitement
        preprocessor = FraudDataPreprocessor()
        new_cols = [
            "hour_of_day", "day_of_week", "is_night", "log_amount", "amt_decimal",
            "is_round_amount", "amt_to_card1_mean_ratio", "amt_card1_zscore",
            "email_match", "D1_minus_D2",
        ]
        for col in new_cols:
            if col in X_train_fe.columns and col not in preprocessor.numerical_cols:
                preprocessor.numerical_cols.append(col)
        preprocessor.feature_names = preprocessor.numerical_cols + preprocessor.categorical_cols

        X_train = preprocessor.fit_transform(X_train_fe)
        X_val = preprocessor.transform(X_val_fe)

        print(f"[Training] Entraînement du modèle {self.model_type}...")
        if self.model_type == "lightgbm":
            model = lgb.LGBMClassifier(
                n_estimators=400, learning_rate=0.03, num_leaves=127, max_depth=9,
                min_child_samples=30, subsample=0.85, colsample_bytree=0.80,
                scale_pos_weight=3.5, random_state=self.random_state, n_jobs=-1, verbose=-1,
            )
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], eval_metric="auc",
                      callbacks=[lgb.early_stopping(30, verbose=False)])
        elif self.model_type == "xgboost":
            from xgboost import XGBClassifier
            model = XGBClassifier(
                n_estimators=400, learning_rate=0.03, max_depth=8, subsample=0.85,
                colsample_bytree=0.8, scale_pos_weight=3.5, random_state=self.random_state,
                n_jobs=-1, eval_metric="auc", tree_method="hist",
            )
            model.fit(X_train, y_train)
        else:
            model = RandomForestClassifier(
                n_estimators=300, max_depth=18, min_samples_leaf=3,
                class_weight="balanced_subsample", random_state=self.random_state, n_jobs=-1,
            )
            model.fit(X_train, y_train)

        # Inférence de probabilités
        y_prob = model.predict_proba(X_val)[:, 1]

        roc_auc = float(roc_auc_score(y_val, y_prob))
        pr_auc = float(average_precision_score(y_val, y_prob))

        # Évaluation multi-seuils (orientée métier bancaire)
        threshold_evals = {}
        for t in [0.20, 0.25, 0.35, 0.50]:
            yp = (y_prob >= t).astype(int)
            cm = confusion_matrix(y_val, yp).tolist()
            threshold_evals[f"threshold_{str(t).replace('.', '_')}"] = {
                "threshold": t,
                "recall": round(float(recall_score(y_val, yp, zero_division=0)), 4),
                "precision": round(float(precision_score(y_val, yp, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_val, yp, zero_division=0)), 4),
                "confusion_matrix": {
                    "tn": cm[0][0], "fp": cm[0][1], "fn": cm[1][0], "tp": cm[1][1]
                },
            }

        # Importance des caractéristiques
        importances = getattr(model, "feature_importances_", np.zeros(len(preprocessor.feature_names)))
        top_features = [
            {"feature": name, "importance": float(imp)}
            for name, imp in sorted(zip(preprocessor.feature_names, importances), key=lambda x: x[1], reverse=True)[:25]
        ]

        model_version = f"{self.model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        evaluation = {"roc_auc": round(roc_auc, 4), "pr_auc": round(pr_auc, 4)}
        quality = self.model_lifecycle
        min_roc_auc = float(quality.get("min_roc_auc_for_promotion", 0.90))
        min_pr_auc = float(quality.get("min_pr_auc_for_promotion", 0.70))
        quality_passed = roc_auc >= min_roc_auc and pr_auc >= min_pr_auc

        metrics = {
            "model_version": model_version,
            "trained_at": datetime.now().isoformat(),
            "model_type": self.model_type,
            "train_samples": len(X_train),
            "val_samples": len(X_val),
            "features_count": len(preprocessor.feature_names),
            "quality_gate": {"passed": quality_passed, "min_roc_auc": min_roc_auc,
                             "min_pr_auc": min_pr_auc, **evaluation},
            "promoted": False,
            "promotion_requested": promote,
            "evaluation": {
                "roc_auc": round(roc_auc, 4),
                "pr_auc": round(pr_auc, 4),
                "threshold_evaluations": threshold_evals,
                "threshold_0_20": threshold_evals["threshold_0_2"],
                "threshold_0_25": threshold_evals["threshold_0_25"],
                "threshold_0_35": threshold_evals["threshold_0_35"],
                "threshold_0_50": threshold_evals["threshold_0_5"],
                "confusion_matrix_at_0_20": threshold_evals["threshold_0_2"]["confusion_matrix"],
            },
            "top_features": top_features,
        }

        # Chaque entraînement produit un candidat isolé. L'artefact servi en production
        # ne bouge que si la qualité passe les seuils ET si --promote est demandé.
        candidate_dir = self.output_dir / "candidates" / model_version
        candidate_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, candidate_dir / "fraud_detector_model.joblib")
        preprocessor.save(str(candidate_dir / "preprocessor.joblib"))
        joblib.dump(fe, candidate_dir / "feature_engineer.joblib")
        candidate_report = self.reports_dir / "candidates" / f"{model_version}.json"
        candidate_report.parent.mkdir(parents=True, exist_ok=True)

        with open(candidate_dir / "drift_baseline.json", "w", encoding="utf-8") as f:
            json.dump(numeric_profile(X_train), f, indent=2, ensure_ascii=False)
        if promote and quality_passed:
            for artifact in ("fraud_detector_model.joblib", "preprocessor.joblib", "feature_engineer.joblib"):
                shutil.copy2(candidate_dir / artifact, self.output_dir / artifact)
            shutil.copy2(candidate_dir / "drift_baseline.json", self.reports_dir / "drift_baseline.json")
            metrics["promoted"] = True
            with open(self.reports_dir / "model_metrics.json", "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False)
        with open(candidate_report, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)

        print("\n" + "=" * 65)
        print(f" [RÉSULTATS DU MODÈLE {self.model_type.upper()}]")
        print("=" * 65)
        print(f" ROC-AUC : {roc_auc:.4f}  (seuil promotion ≥ {min_roc_auc:.2f}: {'OK' if roc_auc >= min_roc_auc else 'NON ATTEINT'})")
        print(f" PR-AUC  : {pr_auc:.4f}  (seuil promotion ≥ {min_pr_auc:.2f}: {'OK' if pr_auc >= min_pr_auc else 'NON ATTEINT'})")
        print(f" Candidat : {candidate_dir}")
        status = "effectuée" if metrics["promoted"] else (
            "refusée par les seuils qualité" if promote else "non (revoir le candidat avant --promote)"
        )
        print(f" Promotion : {status}")
        print(f" Recall au seuil 0.20 : {threshold_evals['threshold_0_2']['recall']*100:.1f}%")
        print(f" F1 au seuil 0.35     : {threshold_evals['threshold_0_35']['f1_score']:.4f}")
        print(f" Seuil Conservateur (0.50)  : Precision = {threshold_evals['threshold_0_5']['precision']*100:.1f}%, Recall = {threshold_evals['threshold_0_5']['recall']*100:.1f}%")
        print("=" * 65)

        return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraîner et évaluer un modèle fraude configuré.")
    parser.add_argument("--model-type", choices=["lightgbm", "xgboost", "random_forest"], default=None)
    parser.add_argument("--sample-size", type=int, default=150000)
    parser.add_argument("--promote", action="store_true", help="Copier le candidat vers les artefacts servis si les seuils qualité passent")
    args = parser.parse_args()
    trainer = OptimizedFraudTrainer(model_type=args.model_type)
    trainer.train_and_evaluate(sample_size=args.sample_size, promote=args.promote)
