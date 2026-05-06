# Ultravox-host: Hausa LLM Server

Standalone WebSocket server for real-time voice interaction: **vLLM** (Hausa Ultravox model, 2 GPUs) + **Whisper** (transcription on CPU). Designed to run on GPU nodes (e.g. AKS with `appusrpool`) and to be deployed via the same pattern as the repo’s [DEPLOYMENT_GUIDE.md](../DEPLOYMENT_GUIDE.md).

---

## What it does

- **HTTP**: `GET /health`, `GET /v1/models`, `POST /v1/summary`, `POST /v1/text/generate`, `POST /v1/chat/completions`
- **WebSocket** `ws://host:8000/v1/realtime`: send audio (base64), get transcript + LLM response; supports tool calls, stage changes, and config (system prompt, tools, language).

Models (Hugging Face) are loaded at startup and cached under `/app/model_cache` (in Kubernetes this is a PVC).

---

## Project layout

| Path | Purpose |
|------|--------|
| **`hausa_llm_server.py`** | FastAPI app: health, `/v1/models`, WebSocket `/v1/realtime`. Loads vLLM (2 GPUs, tensor parallel) and Whisper. |
| **`pyproject.toml`** | Python project and dependencies (torch, vllm, faster-whisper, fastapi, etc.). |
| **`uv.lock`** | Lockfile for reproducible installs; do not edit by hand. Regenerate with `uv lock`. |
| **`Dockerfile`** | Image: CUDA 12.4 base, uv, Python 3.12, `uv sync --frozen --no-dev`, run `hausa_llm_server.py` on port 8000. |
| **`.dockerignore`** | Excludes git, cache, k8s, scripts, etc. from the build context. |
| **`build.sh`** | Builds the Docker image and saves it as `ultravox-llm-image.tar.gz` (for transfer to jump server). |
| **`package-for-transfer.sh`** | Packs `k8s/`, `load-and-push.sh`, and `deploy.sh` into `ultravox-llm-deploy-package.tar.gz`. |
| **`load-and-push.sh`** | **Run on jump server:** loads `ultravox-llm-image.tar.gz` and pushes the image to ACR. |
| **`deploy.sh`** | **Run on jump server:** applies Kubernetes manifests; supports `--setup-cluster` and `--delete`. |
| **`k8s/`** | Kubernetes manifests for deployment (see below). |

### Kubernetes manifests (`k8s/`)

| File | Purpose |
|------|--------|
| **`namespace.yaml`** | Uses the `production` namespace. |
| **`configmap.yaml`** | Env vars: `HOST`, `PORT`, `MODEL_NAME`, `N_GPU`, `WHISPER_MODEL`, `HF_HOME`, `TRANSFORMERS_CACHE`. |
| **`pvc.yaml`** | 80Gi PVC `ultravox-llm-model-cache` for model cache (e.g. Azure Premium SSD). |
| **`deployment.yaml`** | One replica, 2 GPUs, node pool `appusrpool`, probes, volume mount for model cache. |
| **`service.yaml`** | ClusterIP service, port 80 → 8000. |
| **`ingress.yaml`** | NGINX Ingress; host and TLS are configurable (default host example: `ultravox-llm.mtn.ng`). |
| **`hpa.yaml`** | HPA with min/max replicas 1 (one 2-GPU pod). |
| **`nvidia-device-plugin.yaml`** | NVIDIA device plugin (used by `deploy.sh --setup-cluster`). |
| **`kustomization.yaml`** | Kustomize resource list and common labels (optional: `kubectl apply -k k8s/`). |

---

## Prerequisites

- **Local:** Docker, Azure CLI (`az`) logged in, enough disk for the image tarball (~several GB).
- **Jump server:** `kubectl` configured for the AKS cluster, `az` (and optionally Docker) for ACR.
- **Cluster:** GPU node pool (e.g. `appusrpool`) with enough capacity for 2 GPUs per pod; see [DEPLOYMENT_GUIDE.md](../DEPLOYMENT_GUIDE.md) for ACR, Bastion, and cluster details.

---

## Run locally (optional)

```bash
cd Ultravox-host
uv sync --no-dev
export MODEL_NAME=vaghawan/ultravox-mix-data-weights-projector-encoder-best
# If a local checkpoint exists at `subset/checkpoint-13500`, the server will auto-use it.
# To force a specific local path, set MODEL_PATH explicitly:
# export MODEL_PATH=/absolute/or/relative/path/to/subset/checkpoint-13500
# Alternatively, you can put `SUBSET_PATH=...` (or `MODEL_PATH=...`) in a `.env` file.
# If your HF repo contains a subfolder named `checkpoint-13500`, you can use:
# SUBSET_PATH=checkpoint-13500
uv run python hausa_llm_server.py --host 0.0.0.0 --port 8000
```

Requires 2 GPUs and enough VRAM for the vLLM model; Whisper runs on CPU.

---

## How to deploy

Deployment is in three stages: **build and package on your machine**, **transfer to the jump server**, then **load image, push to ACR, and deploy** on the jump server. The flow matches the repo’s [DEPLOYMENT_GUIDE.md](../DEPLOYMENT_GUIDE.md).

### 1. Build and package (local)

From the repo root or from `Ultravox-host/`:

```bash
cd Ultravox-host

# Build Docker image and save as tarball
./build.sh critavbprdne22

# Package k8s manifests and scripts for the jump server
./package-for-transfer.sh
```

You should see:

- `ultravox-llm-image.tar.gz` (Docker image)
- `ultravox-llm-deploy-package.tar.gz` (k8s + scripts)

### 2. Transfer to jump server

Open a Bastion tunnel (Terminal 1), then copy the two tarballs (Terminal 2).

**Terminal 1 – Bastion tunnel:**

```bash
az network bastion tunnel \
  --name bas-ng-bas-prd-ne2-1 \
  --resource-group rg-ng-con-prd-ne2-1 \
  --target-resource-id /subscriptions/e6e24fc1-94b7-4964-97f7-8085654bb468/resourceGroups/rg-it-avb-prd-ne2-2/providers/Microsoft.Compute/virtualMachines/vmavbbasprdne22 \
  --resource-port 22 \
  --port 2222
```

**Terminal 2 – SCP:**

```bash
cd Ultravox-host
scp -P 2222 ultravox-llm-image.tar.gz ultravox-llm-deploy-package.tar.gz vmavbbasprdne22@127.0.0.1:~/
```

### 3. On the jump server: load image, push, deploy

SSH to the jump server (e.g. via `az network bastion ssh` as in the deployment guide), then:

```bash
# Unpack deploy package
tar -xzvf ultravox-llm-deploy-package.tar.gz

# Push image to ACR (set ACR password if needed)
export ACR_PASSWORD="<your-acr-password>"
./load-and-push.sh critavbprdne22

# Deploy to Kubernetes
./deploy.sh
```

**First-time on a cluster** (NVIDIA device plugin + NGINX Ingress not yet installed):

```bash
./deploy.sh --setup-cluster
```

**Remove the deployment:**

```bash
./deploy.sh --delete
```

---

## Text endpoints

### `POST /v1/text/generate`

Generates plain text from either `input` or `messages`.

```bash
curl -X POST http://localhost:8000/v1/text/generate \
  -H "Content-Type: application/json" \
  -d '{
    "model": "fixie-ai/ultravox-v0_6-llama-3_3-70b",
    "system_prompt": "You are a concise support assistant.",
    "input": "Summarize MTN Pulse in one sentence.",
    "temperature": 0.2,
    "max_tokens": 128
  }'
```

### `POST /v1/chat/completions`

OpenAI-style chat completions response format.

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "fixie-ai/ultravox-v0_6-llama-3_3-70b",
    "messages": [
      {"role": "system", "content": "You are a concise support assistant."},
      {"role": "user", "content": "Summarize MTN Pulse in one sentence."}
    ],
    "temperature": 0.2,
    "max_tokens": 128
  }'
```

---

## After deployment

- **Pods:**  
  `kubectl get pods -n production -l app=ultravox-llm -w`
- **Logs:**  
  `kubectl logs -n production -l app=ultravox-llm -f`
- **Ingress / external URL:**  
  `kubectl get ingress -n production`
- **Health (via port-forward):**  
  `kubectl port-forward -n production svc/ultravox-llm 8000:80`  
  then `curl http://localhost:8000/health`

First startup can be slow while models are downloaded and cached on the PVC.

---

## Configuration

- **Env / model:** Edit `k8s/configmap.yaml` (e.g. `MODEL_NAME`, `N_GPU`, `WHISPER_MODEL`). Re-apply with `kubectl apply -f k8s/configmap.yaml` and restart the deployment if needed.
- **Hugging Face token:** Provide `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` via a **Kubernetes Secret** (not a ConfigMap) if you need private model access.
- **Ingress host / TLS:** Edit `k8s/ingress.yaml` (host, TLS block). Re-apply with `kubectl apply -f k8s/ingress.yaml`.
- **Image / ACR:** If you use a different ACR or image name, update the image in `k8s/deployment.yaml` and the ACR name in `build.sh` and `load-and-push.sh`.

---

## Reference

- Repo-wide deployment flow and cluster details: [DEPLOYMENT_GUIDE.md](../DEPLOYMENT_GUIDE.md).
- Dependencies and versions: `pyproject.toml` and `uv.lock` (reproducible installs with `uv sync`).
