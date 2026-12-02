# Agentic AI for Real-Time Banking Fraud Detection on AWS

> **Prototype académique de démonstration** : Ce système analyse des flux de transactions, détecte des comportements inhabituels et assiste un analyste humain via un agent LLM explicable. Il ne constitue pas un système bancaire de production et n'effectue aucun blocage automatique réel.

---

## 1. Architecture Générale

```
[ Générateur temps réel / Dataset IEEE-CIS ]
                   │
                   ▼
       [ Ingestion & Validation (F1) ] ── (Rejet) ──► [ Dead-Letter Queue (DLQ) ]
                   │
                   ▼
     [ Contexte Comportemental (F4) ] (Vélocité 24h, Écart aux habitudes, Changement terminal)
                   │
                   ▼
      [ Modèle ML configurable (F3) ] (LightGBM / XGBoost / Random Forest)
                   │
         Score >= Seuil d'investigation ?
          ┌────────┴────────┐
         OUI               NON
          │                 │
          ▼                 │
[ Agent LLM d'Investigation (F5) ] │
(Facteurs observés, Manques, Incertitude)
          │                 │
          ├──► [ Rapport JSON minimisé dans S3, chiffré KMS ]
          ▼                 ▼
[ Alerte DynamoDB ] ◄──────── [ Persistance Transactions (F8) ]
          │
          ▼
[ Tableau de Bord Streamlit (F7) ]
          │
          ▼
[ Revue Humaine & Décision Analyste (F6) ] ──► [ Journal d'Audit CloudWatch (F9) ]
```

---

## 2. Performances du Modèle de Détection (F3) & Résultats des Expérimentations

Évaluation sur un jeu de validation indépendant de 30 000 transactions (**stratifié, fort déséquilibre de classes** : ~2,5 % de fraudes ; entraînement sur 120 000). Source : `data/reports/model_metrics.json`.

### Comparatif des Cibles Expérimentales Recommandées

| Critère / Métrique | Objectif Recommandé | Valeur Obtenue | Statut | Commentaire Métier |
| :--- | :---: | :---: | :---: | :--- |
| **ROC-AUC** | **> 0.93** | **0.9430** | **ATTEINT ✅** | Pouvoir séparateur global exceptionnel |
| **PR-AUC (Average Precision)** | **> 0.70** | **0.7340** | **ATTEINT ✅** | Métrique reine sur distribution fortement asymétrique |
| **Rappel (Seuil Métier 0.20)** | **> 70 %** | **72.17 %** | **ATTEINT ✅** | **72+ % des fraudes réelles interceptées** |
| **F1-Score (Seuil 0.35)** | **> 0.70** | **0.7052** | **ATTEINT ✅** | Compromis mathématique optimal Precision / Recall |

### Matrice d'Arbitrage Multi-Seuils (Coût Métier Bancaire)

> **Principe économique :** En fraude bancaire, le coût d'un **Faux Négatif** (perte financière directe et litige) est **8 à 15 fois supérieur** au coût de traitement d'un **Faux Positif** (simple appel ou SMS de vérification).

| Seuil | Rappel (Fraudes Détectées) | Précision | F1-Score | Fraudes Manquées (FN) | Fausses Alertes (FP) | Profil d'Usage |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0.20** | **72.2 %** | **57.5 %** | **0.6402** | **221** | 423 | **Seuil d'alerte recommandé (Sécurité maximale)** |
| **0.25** | **69.3 %** | **65.2 %** | **0.6716** | 244 | 294 | Seuil équilibré flux soutenu |
| **0.35** | **65.4 %** | **76.6 %** | **0.7052** | 275 | 159 | **F1 maximal théorique** |
| **0.50** | **58.8 %** | **85.2 %** | **0.6960** | 327 | 81 | Seuil conservateur (Trop de fraudes manquées) |

### Enseignements des Expérimentations
1. **SMOTE** : Conformément aux mises en garde, SMOTE produit une dégradation légère (ROC-AUC à 0.9201, PR-AUC à 0.654) due à l'interpolation synthétique dans un espace creux de 70+ variables.
2. **`scale_pos_weight`** : Bien supérieur à SMOTE (testé à 4.5 : rappel de 44 % à 55 % au seuil 0.50), il pondère le gradient sans déformer la structure des données. Le modèle final utilise 3.5.
3. **Feature Engineering Comportemental** : Les ratios par porteur (`amt_to_card1_mean_ratio`), la décomposition temporelle de `TransactionDT` et les centimes ont augmenté le PR-AUC de **+0.055**.

---

## Déploiement AWS

L'architecture serverless est déployée sur AWS Academy Learner Lab dans la pile `fraud-detection-staging` : Kinesis → Lambda (modèle embarqué dans une image Docker) → DynamoDB, investigation orchestrée par Step Functions, notification SNS et observabilité CloudWatch. Les ressources et commandes de démonstration sont dans [infrastructure/README_DEPLOIEMENT.md](infrastructure/README_DEPLOIEMENT.md).

Les mêmes modules tournent en local (`APP_MODE=local`, stockage fichier, sans frais) ou sur AWS (`APP_MODE=live`), voir `.env.example`.

---

## 3. Structure du Projet

```plaintext
aws/
├── config/
│   └── settings.yaml                      # Configuration des seuils, hyperparamètres et AWS
├── data/
│   ├── models/                            # Modèle sérialisé (.joblib), feature engineer et préprocesseur
│   ├── reports/                           # Métriques JSON et rapports d'évaluation EDA / benchmarks
│   └── storage/                           # Persistance locale (Mock DynamoDB/S3 sans frais)
├── ieee-fraud-detection/                  # Dataset source IEEE-CIS (train/test transactions & identity)
├── infrastructure/
│   ├── cloudformation_template.yaml       # Template IaC (Kinesis, DynamoDB, S3, SNS, CloudWatch)
│   └── step_functions_definition.json     # Machine d'état Step Functions (Orchestration AWS)
├── src/
│   ├── agent/
│   │   ├── llm_investigator.py            # Agent LLM avec contraintes strictes et sortie structurée
│   │   ├── prompts.py                     # Prompts versionnés et sérialisation du contexte
│   │   └── schemas.py                     # Schémas et contrats Pydantic (Section 4)
│   ├── aws/
│   │   ├── adapter.py                     # Double adaptateur : Local Mock ↔ AWS Boto3
│   │   └── orchestration.py               # Pipeline d'orchestration end-to-end
│   ├── behavioral/
│   │   └── context_engine.py              # Moteur d'historique glissant et signaux d'anomalie
│   ├── dashboard/
│   │   └── app.py                         # Interface interactive Streamlit (Supervision & Revue)
│   ├── data/
│   │   ├── explorer.py                    # Exploration statistique du dataset (EDA)
│   │   ├── feature_engineer.py            # Ingénierie des caractéristiques comportementales
│   │   └── preprocessor.py                # Pipeline de prétraitement sans fuite de cible
│   ├── models/
│   │   ├── experiment.py                  # Étude comparative : SMOTE, scale_pos_weight, seuils
│   │   ├── scorer.py                      # Service d'inférence temps réel et seuillage
│   │   ├── train.py                       # Entraînement LightGBM, XGBoost ou Random Forest
│   │   └── drift.py                       # Profil de référence et score PSI de dérive
│   └── stream/
│       ├── generator.py                   # Ingestion temps réel et file de rejet (DLQ)
│       └── seed_demo.py                   # Injection de transactions de test
├── tests/
│   ├── test_fraud_system.py               # Tests unitaires et d'intégration pytest
│   └── test_dynamic_modeling.py           # Tests choix du modèle, dérive et prompt LLM
├── requirements.txt
└── README.md
```

---

## 4. Guide d'Exécution & Démarrage Rapide

### A. Prérequis et Activation de l'Environnement Virtuel

Si vous utilisez un environnement virtuel `.venv`, activez-le avant d'exécuter les scripts :

- **PowerShell (Windows)** :
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
  *(Si l'exécution de scripts est restreinte dans PowerShell : `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`)*
- **Invite de commandes (cmd.exe)** :
  ```cmd
  .\.venv\Scripts\activate.bat
  ```
- **Bash / Linux / macOS** :
  ```bash
  source .venv/bin/activate
  ```

Installation / mise à jour des dépendances :
```bash
pip install -r requirements.txt
```

---

### B. Validation par les Tests Unitaires & d'Intégration
Pour vérifier le bon fonctionnement de tous les modules (ingestion, DLQ, absence de fuite de cible, inférence ML, détection d'anomalies comportementales, agent LLM et audit) :
```bash
pytest tests
```
(25 tests, sans appel AWS : Kinesis, SQS, Step Functions et DynamoDB sont simulés.)

---

### C. Exploration des Données (EDA - F2)
Pour analyser la distribution des transactions, le taux de fraude réel (~2.5 %) et les jointures Identity :
```bash
python src/data/explorer.py
```

---

### D. Benchmark & Expérimentations d'Optimisation ML
Pour reproduire la comparaison (Feature Engineering, SMOTE vs `scale_pos_weight`, analyse coût métier bancaire et recherche de seuils optimaux) :
```bash
python src/models/experiment.py
```

---

### E. Entraînement d'un candidat (F3)
Le type se choisit dans `config/settings.yaml` (`detection.model_type`) ou en argument. Par défaut, l'entraînement crée un candidat isolé sous `data/models/candidates/` et ne remplace pas les artefacts utilisés par le scoring :
```bash
python src/models/train.py --model-type xgboost --sample-size 150000
```
Les choix disponibles sont `lightgbm`, `xgboost` et `random_forest`. Le rapport candidat est écrit dans `data/reports/candidates/`. Après avoir vérifié les métriques, vous pouvez demander la promotion ; elle n'est appliquée que si ROC-AUC ≥ 0,90 et PR-AUC ≥ 0,70 :
```bash
python src/models/train.py --model-type xgboost --sample-size 150000 --promote
```
Ces seuils sont des garde-fous de démonstration, à ajuster selon le coût des fausses alertes et des fraudes manquées. Ils ne remplacent pas une validation temporelle métier. Un changement de colonnes ou de sens des variables nécessite aussi une adaptation du prétraitement, puis les tests.

### F. Contrôle de dérive
Une promotion génère `data/reports/drift_baseline.json`. Pour le modèle fourni, vous pouvez initialiser un profil de référence à partir des premières lignes des données d'entraînement :
```bash
python scripts/check_data_drift.py ieee-fraud-detection/train_transaction.csv --identity-csv ieee-fraud-detection/train_identity.csv --limit 120000 --initialize-baseline
```
Comparez ensuite un nouveau lot avant de planifier un réentraînement :
```bash
python scripts/check_data_drift.py ieee-fraud-detection/test_transaction.csv --identity-csv ieee-fraud-detection/test_identity.csv --limit 50000
```
Le rapport affiche les variables dont le PSI atteint 0,20 ; la commande retourne le code 2 si une dérive est détectée. Cela déclenche une analyse et une évaluation sur des données étiquetées, pas un réentraînement automatique. Vérifiez les résultats d'analystes dès qu'ils sont disponibles et comparez le candidat au modèle en service avant promotion.

### G. Deterministic investigation
L'agent conserve un mode local `mock` sans frais et peut appeler Bedrock avec `LLM_PROVIDER=bedrock`. Le modèle par défaut est configurable (`BEDROCK_MODEL_ID=amazon.nova-micro-v1:0` dans `us-east-1`). Les prompts versionnés sont dans `src/agent/prompts.py`. Le contexte est limité aux signaux nécessaires ; aucune décision de blocage n'est déléguée au LLM et une réponse non conforme déclenche le repli déterministe. Dans Learner Lab, l'appel dépend des permissions Bedrock du rôle et de l'accès au modèle.

### H. Injection de Données de Démonstration (Flux & Alertes)
Pour alimenter la base de données locale avec un lot initial de transactions simulées et d'alertes à réviser :
```bash
python src/stream/seed_demo.py
```

---

### I. Lancement du Tableau de Bord Streamlit (F7)
Pour démarrer l'interface web de supervision et de revue analyste :

```bash
streamlit run src/dashboard/app.py
```

Ou directement avec l'interpréteur de votre environnement virtuel :
```powershell
.\.venv\Scripts\streamlit.exe run src/dashboard/app.py
```

Le tableau de bord s'ouvrira automatiquement à l'adresse locale : `http://localhost:8501`.

---

## 5. Garde-fous et Éthique de l'IA (Human-in-the-Loop)

1. **Aucun blocage unilatéral** : L'agent LLM ne prend aucune décision bancaire finale. Il produit une explication factuelle structurée pour éclairer l'analyste.
2. **Pas d'hallucination de données** : Le prompt contraint interdit à l'agent d'extrapoler des faits non présents dans les signaux comportementaux ou la transaction.
3. **Auditabilité complète** : Chaque décision de l'analyste (statut, note explicative) est horodatée et consignée dans le journal d'audit (`audit_log.jsonl` / CloudWatch).
4. **Préservation de la confidentialité (PII)** : Seules les variables synthétisées et pseudonymisées sont transmises à l'agent IA.
