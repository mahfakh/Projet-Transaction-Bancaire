# Déploiement complet sur AWS (AWS Academy Learner Lab), depuis la racine du projet :
#   .\infrastructure\deploy.ps1
#   .\infrastructure\deploy.ps1 -AlertEmail "vous@exemple.com"   # + e-mails pour les alertes HIGH
#   .\infrastructure\deploy.ps1 -SkipBuild                         # redéploie la pile sans reconstruire l'image
#   .\infrastructure\deploy.ps1 -SageMakerEndpointName fraud-model-prototype   # scoring via SageMaker
#
# Prérequis LLM local : modèle GGUF dans data/llm/ (voir infrastructure/README_DEPLOIEMENT.md)
#
# Étapes : 1) construit l'image Docker  2) l'envoie UNE fois dans ECR (étiquetée avec le commit git)
#          3) déploie la pile SAM, dont les 3 fonctions Lambda partagent cette image.
param(
    [string]$Region = "us-east-1",
    [string]$Repository = "fraud-detection-lambda",
    [ValidateSet("prototype", "staging", "production")][string]$Environment = "staging",
    [string]$AlertEmail = "",
    [ValidateSet("mock", "bedrock", "local")][string]$LlmProvider = "local",
    [string]$SageMakerEndpointName = "",   # vide = modèle de scoring embarqué dans la Lambda
    [switch]$SkipBuild
)
$ErrorActionPreference = "Stop"
$env:SAM_CLI_TELEMETRY = "0"
Set-Location (Split-Path $PSScriptRoot -Parent)

function Invoke-Checked([scriptblock]$Command, [string]$Step) {
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "Échec de l'étape : $Step (code $LASTEXITCODE)" }
}

$aws = (Get-Command aws -ErrorAction SilentlyContinue).Source
if (-not $aws) { $aws = "C:\Program Files\Amazon\AWSCLIV2\aws.exe" }
$sam = (Get-Command sam -ErrorAction SilentlyContinue).Source
if (-not $sam) {
    $userSam = Join-Path $env:LOCALAPPDATA "Programs\Amazon\AWSSAMCLI\bin\sam.cmd"
    if (Test-Path $userSam) { $sam = $userSam }
    else { $sam = "C:\Program Files\Amazon\AWSSAMCLI\bin\sam.cmd" }
}

Write-Host "== Vérification des identifiants AWS" -ForegroundColor Cyan
$account = & $aws sts get-caller-identity --query Account --output text
if ($LASTEXITCODE -ne 0) { throw "Identifiants AWS invalides ou expirés : recopiez le bloc 'AWS Details' du Learner Lab dans ~/.aws/credentials" }

$registry = "$account.dkr.ecr.$Region.amazonaws.com"
$stackName = "fraud-detection-$Environment"
$tag = (git rev-parse --short HEAD).Trim()
if (git status --porcelain) { $tag = "$tag-dirty-$(Get-Date -Format 'HHmmss')" }  # modifications non commitées
$imageUri = "$registry/${Repository}:$tag"

if (-not $SkipBuild) {
    Write-Host "== Dépôt ECR $Repository" -ForegroundColor Cyan
    & $aws ecr describe-repositories --repository-names $Repository --region $Region *> $null
    if ($LASTEXITCODE -ne 0) {
        Invoke-Checked { & $aws ecr create-repository --repository-name $Repository --region $Region --image-scanning-configuration scanOnPush=true | Out-Null } "création du dépôt ECR"
    }

    Write-Host "== Construction de l'image ($tag)" -ForegroundColor Cyan
    Invoke-Checked { docker build --platform linux/amd64 --provenance=false -t "${Repository}:$tag" . } "docker build"

    Write-Host "== Envoi unique de l'image vers ECR" -ForegroundColor Cyan
    # Le tube passe par cmd : Windows PowerShell 5.1 altère les données transmises entre deux
    # programmes natifs (retour chariot ajouté), ce qui corrompt le mot de passe ECR (erreur 400).
    Invoke-Checked { cmd /c "`"$aws`" ecr get-login-password --region $Region | docker login --username AWS --password-stdin $registry" } "connexion à ECR"
    Invoke-Checked { docker tag "${Repository}:$tag" $imageUri } "docker tag"
    Invoke-Checked { docker push $imageUri } "docker push"
} else {
    $imageUri = & $aws lambda get-function --function-name "fraud-score-$Environment" --region $Region --query "Code.ImageUri" --output text
    Write-Host "== Image actuelle réutilisée : $imageUri" -ForegroundColor Cyan
}

Write-Host "== Déploiement de la pile (CloudFormation via SAM)" -ForegroundColor Cyan
$overrides = "ImageUri=$imageUri Environment=$Environment LlmProvider=$LlmProvider SageMakerEndpointName=$SageMakerEndpointName"
if ($AlertEmail) { $overrides += " AlertEmail=$AlertEmail" }
# --image-repository : exigé par SAM pour les fonctions de type Image (l'image est déjà dans ECR, rien n'est renvoyé)
Invoke-Checked { & $sam deploy --stack-name $stackName --parameter-overrides $overrides --image-repository "$registry/$Repository" --no-confirm-changeset } "sam deploy"

Write-Host "`n== Terminé. Ressources créées :" -ForegroundColor Green
& $aws cloudformation describe-stacks --stack-name $stackName --region $Region --query "Stacks[0].Outputs[].[OutputKey,OutputValue]" --output table
if ($AlertEmail) { Write-Host "Pensez à cliquer sur le lien de confirmation envoyé à $AlertEmail." -ForegroundColor Yellow }
