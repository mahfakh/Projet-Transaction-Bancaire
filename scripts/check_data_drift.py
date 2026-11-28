"""Compare un lot IEEE-CIS au profil utilisé lors du dernier entraînement."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.models.drift import compare_profiles
from src.config import get_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transactions_csv", help="CSV du lot à contrôler")
    parser.add_argument("--identity-csv", help="CSV identity à joindre si disponible")
    parser.add_argument("--limit", type=int, default=50000, help="Nombre maximum de lignes à lire")
    parser.add_argument("--initialize-baseline", action="store_true",
                        help="Enregistrer ce lot comme référence au lieu de le comparer")
    args = parser.parse_args()

    raw = pd.read_csv(args.transactions_csv, nrows=args.limit)
    if args.identity_csv:
        identity = pd.read_csv(args.identity_csv, nrows=args.limit)
        raw = raw.merge(identity, on="TransactionID", how="left")
    raw = raw.drop(columns=["isFraud"], errors="ignore")
    fe = joblib.load(BASE_DIR / "data" / "models" / "feature_engineer.joblib")
    preprocessor = joblib.load(BASE_DIR / "data" / "models" / "preprocessor.joblib")
    features = preprocessor.transform(fe.transform(raw))
    baseline_path = BASE_DIR / "data" / "reports" / "drift_baseline.json"
    if args.initialize_baseline:
        from src.models.drift import numeric_profile
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(json.dumps(numeric_profile(features), indent=2), encoding="utf-8")
        print(f"Profil de référence créé pour {len(features)} lignes : {baseline_path}")
        return 0
    if not baseline_path.exists():
        raise FileNotFoundError("Profil absent : initialisez-le depuis les données d'entraînement avec --initialize-baseline")
    profile = json.loads(baseline_path.read_text(encoding="utf-8"))
    threshold = float(get_config().model_lifecycle.get("drift_psi_threshold", 0.2))
    results = compare_profiles(profile, features, threshold=threshold)
    drifted = {name: item for name, item in results.items() if item["status"] == "drift"}
    print(json.dumps({"rows": len(features), "threshold_psi": threshold, "drifted_features": drifted,
                      "features_checked": len(results)}, indent=2, ensure_ascii=False))
    return 2 if drifted else 0


if __name__ == "__main__":
    raise SystemExit(main())
