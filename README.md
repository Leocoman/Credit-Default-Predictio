# Credit Default MLOps — VS Code project

Projeto end-to-end de previsão de incumprimento de cartão de crédito, baseado no notebook original fornecido. O treino usa o dataset **UCI Default of Credit Card Clients**, `RandomOverSampler` dentro de `imblearn Pipeline` e `RandomForestClassifier` otimizado com `RandomizedSearchCV`.

## 1. Requisitos

- Windows 10/11
- Python 3.11
- VS Code
- Docker Desktop (para API + Prometheus + Grafana)
- Git e DVC

## 2. Abrir no VS Code e criar o ambiente

1. Extrai o ZIP.
2. Abre a pasta `Credit_Default_MLOps` no VS Code.
3. Abre Terminal → New Terminal (PowerShell).

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Se o PowerShell bloquear a ativação:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 3. Reproduzir o treino original (agora incluído)

O notebook fornecido confirma o fluxo completo: 30.000 registos, remoção de ID, tratamento de `EDUCATION`/`MARRIAGE`, imputação e normalização numéricas, One-Hot Encoding, Random Over-Sampling apenas nos folds de treino, split estratificado 80/20, comparação de três modelos e otimização do Random Forest com 5-fold CV.

Executa:

```powershell
python scripts/download_data.py
python scripts/train.py
```

O dataset bruto é descarregado do UCI para `data/raw/`. O script de treino recria o modelo e atualiza:
- `artifacts/credit_default_model.joblib`
- `artifacts/model_metadata.json`
- `artifacts/reference_data.csv`
- `artifacts/cv_model_comparison.csv`
- `artifacts/feature_importance.csv`
- `data/processed/test_data.csv`

A pesquisa aleatória executa 12 configurações × 5 folds, por isso pode demorar. Pequenas diferenças nas métricas podem ocorrer entre versões/ambientes; usa o notebook original como referência dos resultados reportados.

### Resultados de referência do notebook

| Métrica | Valor |
|---|---:|
| Melhor CV ROC-AUC | 0.7803 |
| Test ROC-AUC | 0.7735 |
| Accuracy | 0.7783 |
| Precision (classe 1) | 0.4991 |
| Recall (classe 1) | 0.5953 |
| F1 (classe 1) | 0.5430 |

Parâmetros selecionados no notebook: `n_estimators=300`, `max_depth=8`, `min_samples_split=2`, `min_samples_leaf=4`, `max_features=sqrt`.

## 4. Validar e avaliar os artefactos

```powershell
python scripts/validate_artifacts.py
python scripts/evaluate.py
```

As métricas recalculadas são guardadas em `reports/metrics.json`.

## 5. Executar a API localmente

```powershell
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Endpoints:
- http://127.0.0.1:8000/health
- http://127.0.0.1:8000/schema
- http://127.0.0.1:8000/docs
- http://127.0.0.1:8000/metrics

### Enviar uma previsão

```python
import pandas as pd
import requests

frame = pd.read_csv("data/processed/test_data.csv")
target = "default payment next month"
row = frame.drop(columns=[target]).iloc[0].to_dict()
payload = {"features": {key: float(value) for key, value in row.items()}}
response = requests.post("http://127.0.0.1:8000/predict", json=payload, timeout=30)
print(response.status_code, response.json())
```

Cada previsão é registada em `logs/predictions.jsonl`.

## 6. MLflow

Noutro terminal, com o ambiente ativado:

```powershell
python scripts/log_mlflow.py
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Abre http://127.0.0.1:5000. O script regista parâmetros, métricas, metadados, dados e modelo. A lista `skops_trusted_types` deve ser usada apenas para este artefacto de origem confiável.

## 7. DVC — pipeline de dados e treino

```powershell
git init
dvc init
dvc repro
dvc status
```

O `dvc.yaml` contém duas etapas: `download_data` (obtém o XLS original do UCI) e `train` (reproduz preparação, comparação, tuning, avaliação e gravação dos artefactos). Depois, versiona o projeto:

```powershell
git add .
git commit -m "Add reproducible credit default ML pipeline"
```

## 8. Docker + Prometheus + Grafana

Com Docker Desktop aberto:

```powershell
docker compose up --build -d
docker compose ps
```

- API: http://localhost:8000/docs
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000 (login inicial `admin` / `admin`; altera a password no primeiro acesso)

No Grafana, adiciona uma fonte Prometheus com URL `http://prometheus:9090`, depois cria um dashboard com as métricas `http_request_duration_seconds_*` e `http_requests_total` (os nomes podem variar com a versão do instrumentator).

Parar os serviços:
```powershell
docker compose down
```

## 9. Logs e Data Drift

Após pelo menos 20 previsões:
```powershell
python monitoring/data_drift.py
```

O relatório HTML é criado em `reports/data_drift_report.html`. O script compara features recebidas pela API com a distribuição de referência em `artifacts/reference_data.csv`.

## 10. Condições de re-treino e feedback

Considerar re-treino quando:
- o data drift é sinalizado em várias janelas consecutivas;
- existe um volume mínimo de novos dados com rótulos reais (o resultado do incumprimento só fica conhecido depois);
- ROC-AUC, Recall ou F1 em dados recentes descem abaixo dos limites definidos pela equipa.

O feedback deve guardar features, previsão, probabilidade, timestamp e, quando disponível, o rótulo real posterior. O novo candidato deve ser treinado com dados atualizados, avaliado num holdout temporal e comparado com o modelo em produção. Promover apenas se cumprir os critérios; manter o modelo anterior para rollback.

## 11. Limitações

O conjunto UCI é histórico e refere-se a clientes de cartão de crédito em Taiwan. Os resultados são académicos; não constituem política de crédito pronta para uso real. Os valores de receita/perda do notebook são cenários ilustrativos. Antes de qualquer aplicação real seriam necessárias validação temporal, calibração de probabilidades, avaliação de fairness, revisão regulatória e monitorização contínua.
