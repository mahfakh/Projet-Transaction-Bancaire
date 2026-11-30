# Image unique pour les 3 fonctions Lambda (scoring Kinesis, investigation, création d'alerte).
# Le template choisit le handler de chaque fonction (ImageConfig.Command).
#
# Construction (depuis la racine du projet) :
#   docker build --platform linux/amd64 --provenance=false -t fraud-detection-lambda .
# --provenance=false : Lambda refuse les images multi-manifestes générées par défaut par Docker.

# --- Étape 1 : compilation de llama-cpp-python (LLM local de l'agent, LLM_PROVIDER=local)
# Compilé pour un x86-64 générique avec AVX2 (GGML_NATIVE=OFF) : le binaire ne dépend pas
# du processeur de la machine de build et tourne sur les processeurs des Lambdas.
FROM public.ecr.aws/lambda/python:3.13 AS llama-build
RUN dnf install -y gcc gcc-c++ cmake make && dnf clean all
RUN CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON" \
    pip wheel --no-cache-dir --no-deps --wheel-dir /wheels llama-cpp-python==0.3.30

# --- Étape 2 : image finale
FROM public.ecr.aws/lambda/python:3.13

# LightGBM et llama.cpp ont besoin de la bibliothèque OpenMP (libgomp), absente de l'image de base
RUN dnf install -y libgomp && dnf clean all

COPY requirements-lambda.txt ${LAMBDA_TASK_ROOT}/
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements-lambda.txt

COPY --from=llama-build /wheels /tmp/wheels
RUN pip install --no-cache-dir /tmp/wheels/*.whl && rm -rf /tmp/wheels

# Le LLM de l'agent (Qwen2.5-1.5B-Instruct, GGUF ~1 Go) n'est PAS dans l'image : Lambda lit
# l'image à ~7 Mo/s au démarrage à froid (~170 s). La Lambda le télécharge dans /tmp au
# premier appel (LOCAL_LLM_MODEL_URL, voir infrastructure/template.yaml).

# Code, configuration et modèle entraîné (le modèle tourne DANS la Lambda : pas d'endpoint SageMaker)
COPY config/ ${LAMBDA_TASK_ROOT}/config/
COPY src/ ${LAMBDA_TASK_ROOT}/src/
COPY data/models/ ${LAMBDA_TASK_ROOT}/data/models/
COPY data/reports/model_metrics.json ${LAMBDA_TASK_ROOT}/data/reports/model_metrics.json

# Sur AWS, toujours en mode live (DynamoDB) ; le template peut surcharger ces valeurs
ENV APP_MODE=live \
    PYTHONDONTWRITEBYTECODE=1

CMD ["src.aws.lambda_handler.score_handler"]
