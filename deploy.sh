#!/bin/bash
# Deploy Ultravox LLM to Kubernetes. Run on the jump server with kubectl access.
# Usage: ./deploy.sh [--setup-cluster] [--delete]

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
K8S_DIR="${SCRIPT_DIR}/k8s"

SETUP_CLUSTER=false
DELETE=false
for arg in "$@"; do
    case $arg in
        --setup-cluster) SETUP_CLUSTER=true ;;
        --delete)        DELETE=true ;;
    esac
done

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}Ultravox LLM Kubernetes Deployment${NC}"
echo -e "${GREEN}========================================${NC}"

if [ "$DELETE" = true ]; then
    echo -e "${YELLOW}Deleting Ultravox LLM deployment...${NC}"
    kubectl delete -f "${K8S_DIR}/hpa.yaml" --ignore-not-found
    kubectl delete -f "${K8S_DIR}/ingress.yaml" --ignore-not-found
    kubectl delete -f "${K8S_DIR}/deployment.yaml" --ignore-not-found
    kubectl delete -f "${K8S_DIR}/service.yaml" --ignore-not-found
    kubectl delete -f "${K8S_DIR}/configmap.yaml" --ignore-not-found
    kubectl delete -f "${K8S_DIR}/pvc.yaml" --ignore-not-found
    echo -e "${GREEN}Deletion complete.${NC}"
    exit 0
fi

if [ "$SETUP_CLUSTER" = true ]; then
    echo -e "${YELLOW}Setting up cluster prerequisites...${NC}"
    echo "Installing NVIDIA Device Plugin..."
    kubectl apply -f "${K8S_DIR}/nvidia-device-plugin.yaml"
    echo "Installing NGINX Ingress Controller..."
    kubectl apply -f https://raw.githubusercontent.com/kubernetes/ingress-nginx/controller-v1.10.0/deploy/static/provider/cloud/deploy.yaml
    echo -e "${GREEN}Waiting for Ingress Controller...${NC}"
    kubectl wait --namespace ingress-nginx --for=condition=ready pod --selector=app.kubernetes.io/component=controller --timeout=120s || true
fi

echo -e "${YELLOW}Creating namespace...${NC}"
kubectl apply -f "${K8S_DIR}/namespace.yaml"

echo -e "${YELLOW}Applying PVC...${NC}"
kubectl apply -f "${K8S_DIR}/pvc.yaml"

echo -e "${YELLOW}Applying ConfigMap...${NC}"
kubectl apply -f "${K8S_DIR}/configmap.yaml"

echo -e "${YELLOW}Applying Service...${NC}"
kubectl apply -f "${K8S_DIR}/service.yaml"

echo -e "${YELLOW}Applying Deployment...${NC}"
kubectl apply -f "${K8S_DIR}/deployment.yaml"

echo -e "${YELLOW}Applying Ingress...${NC}"
kubectl apply -f "${K8S_DIR}/ingress.yaml"

echo -e "${YELLOW}Applying HPA...${NC}"
kubectl apply -f "${K8S_DIR}/hpa.yaml"

echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}Deployment Complete!${NC}"
echo -e "${GREEN}========================================${NC}"
echo -e "${YELLOW}Status:${NC}"
kubectl get pods -n production -l app=ultravox-llm
echo ""
kubectl get svc,ingress -n production
echo ""
echo "Watch pods: kubectl get pods -n production -w"
echo "Logs:      kubectl logs -n production -l app=ultravox-llm -f"
echo ""
