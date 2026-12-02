# Déploiement AWS (AWS Academy Learner Lab)

## Architecture déployée

```
kinesis_producer.py (PC) ──► Kinesis (1 shard) ──► Lambda fraud-score ──► DynamoDB (transactions, historique porteurs)
                                                      │  └─ événement invalide / échec répété ──► SQS fraud-dlq
                                                      └─ risque INVESTIGATE ou HIGH ──► Step Functions fraud-investigation
                                                             InvestigateTransaction (Lambda) → CreateAlert (Lambda, DynamoDB + métrique + rapport S3 chiffré)
                                                             → si HIGH : NotifyAnalyst (SNS e-mail) → AwaitHumanReview
Tableau de bord Streamlit (APP_MODE=live) ──► lit / met à jour les alertes DynamoDB (revue humaine)
CloudWatch : logs JSON des Lambdas, métrique HighRiskAlertCount (EMF), alarme ≥ 5 alertes HIGH / 5 min
S3 : rapports JSON minimisés, bucket privé chiffré avec KMS, expiration automatique après 30 jours
```

Spécificités AWS Academy : toutes les ressources utilisent le rôle existant **LabRole** (création de
rôles interdite) ; région **us-east-1**; analyse locale ou déterministe uniquement.

### Scoring du modèle : Lambda ou SageMaker

Par défaut, la pile SAM utilise le modèle embarqué dans l'image Lambda. Le paramètre
`SageMakerEndpointName` reste vide. Pour utiliser SageMaker, déployez d'abord le modèle
avec `scripts/package_sagemaker_model.py`, `Dockerfile.sagemaker` et
`infrastructure/sagemaker/template.yaml`, puis renseignez le nom exact de l'endpoint
dans le paramètre `SageMakerEndpointName` de la pile SAM. Le `LabRole` doit autoriser
`sagemaker:InvokeEndpoint`. Sans endpoint accessible, laissez le paramètre vide afin
que le scoring local à Lambda reste actif.

### Agent LLM : modèle open source embarqué (LLM_PROVIDER=local)

Bedrock est entièrement bloqué dans AWS Academy (tous les modèles renvoient `AccessDeniedException`,
y compris pour LabRole). L'agent utilise donc par défaut un LLM open source exécuté **dans** la
Lambda d'investigation : Qwen2.5-1.5B-Instruct (GGUF Q4_K_M, ~1 Go) via llama.cpp
(`llama-cpp-python`, compilé dans le `Dockerfile`). La sortie est contrainte par un schéma JSON,
puis validée comme une réponse Bedrock ; en cas d'échec, repli déterministe signalé
(`generated_by = rule_based_fallback`). Les investigations réussies portent
`generated_by = local:qwen2.5-1.5b-instruct-q4_k_m`.

La Lambda `fraud-investigate` dispose de 6 144 Mo (≈ 4 vCPU) et 180 s ; facturation à l'usage uniquement.

Le modèle n'est pas versionné (trop volumineux). Avant la première construction de l'image :

```powershell
New-Item -ItemType Directory -Force data\llm
curl.exe -L -o data\llm\qwen2.5-1.5b-instruct-q4_k_m.gguf https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf
```

## Coût estimé (budget Learner Lab : 50 $)

| Ressource | Coût |
|---|---|
| Kinesis, 1 shard provisionné | ~0,36 $/jour **même sans trafic** → supprimer après la soutenance |
| Lambda, DynamoDB à la demande, SQS, SNS, Step Functions | ~0 $ au volume d'une démonstration |
| ECR (image ~0,4 Go compressée), CloudWatch Logs (7 jours) | quelques centimes |

## Prérequis (une fois)

- Docker Desktop démarré, AWS CLI et AWS SAM CLI installés
- Identifiants du Learner Lab dans `~/.aws/credentials` (à recopier à chaque session : *AWS Details* → *AWS CLI*)
- Vérification : `aws sts get-caller-identity`

## Déployer

Depuis la racine du projet :

```powershell
.\infrastructure\deploy.ps1
```

Le script construit l'image Docker, l'envoie **une seule fois** dans le dépôt ECR `fraud-detection-lambda`
(étiquetée avec le commit git, pour savoir quelle version tourne), puis déploie la pile SAM :
les 3 fonctions Lambda partagent cette image. Par défaut, il crée la pile `fraud-detection-staging`
et des ressources suffixées `staging` : l'ancienne pile `fraud-detection-lab` possède déjà plusieurs
noms `prototype` (Kinesis, tables et SNS). Cette pile existante est conservée. Le shard staging ajoute
environ **0,36 $/jour** tant que la pile tourne.

Options :

```powershell
.\infrastructure\deploy.ps1 -AlertEmail "vous@exemple.com"   # e-mails pour les alertes HIGH (cliquer le lien de confirmation)
.\infrastructure\deploy.ps1 -SkipBuild                         # modifier la pile sans renvoyer l'image
.\infrastructure\deploy.ps1 -Environment production           # utiliser les ressources suffixées production
.\infrastructure\deploy.ps1 -LlmProvider mock                  # analyse déterministe uniquement (sans LLM)
.\infrastructure\deploy.ps1 -SageMakerEndpointName fraud-model-prototype   # scoring via l'endpoint SageMaker
```

## Démonstration

```powershell
# Envoyer des transactions (normales, frauduleuses, 2 invalides, 1 attaque « carte compromise »)
.\.venv\Scripts\python.exe src\stream\kinesis_producer.py --stream banking-transactions-staging --count 30 --fraud-ratio 0.3 --invalid 2 --attack 1

# Tableau de bord sur les données AWS réelles
$env:APP_MODE="live"; $env:ALERTS_TABLE="FraudDetectionAlerts-staging"; $env:TRANSACTIONS_TABLE="FraudDetectionTransactions-staging"; $env:CARD_HISTORY_TABLE="FraudDetectionCardHistory-staging"
.\.venv\Scripts\streamlit.exe run src\dashboard\app.py
```

Dans la console AWS : *Step Functions* → `fraud-investigation-staging` (graphe de chaque exécution),
*CloudWatch* → *Log groups* `/aws/lambda/fraud-*`, *SQS* → `fraud-dlq-staging` (événements rejetés).

Pour afficher les rejets dans la page **Rejets · revue DLQ** du tableau analyste, configurez
`DLQ_URL` avec la sortie `DeadLetterQueueUrl` de la pile et accordez au rôle utilisé par Streamlit
`sqs:ReceiveMessage` sur cette file. La page est en lecture seule et ne supprime pas les messages.
Le bouton **Envoyer le scénario suspect de démonstration** envoie cinq événements synthétiques liés
au même profil afin de tester l'escalade comportementale et le déclenchement d'une investigation.

## Tout supprimer (indispensable après la soutenance)

```powershell
sam delete --stack-name fraud-detection-staging --region us-east-1
aws ecr delete-repository --repository-name fraud-detection-lambda --force --region us-east-1
```

## Tester l'image localement (sans AWS)

```powershell
docker build --platform linux/amd64 --provenance=false -t fraud-detection-lambda .
docker run --rm -p 9000:8080 -e APP_MODE=local -e LLM_PROVIDER=mock fraud-detection-lambda src.aws.lambda_handler.investigate_handler
# puis POST d'un événement sur http://localhost:9000/2015-03-31/functions/function/invocations
```
