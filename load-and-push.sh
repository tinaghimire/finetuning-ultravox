#!/bin/bash
# Load Docker image from tar.gz and push to ACR. Run on the jump server.
# Usage: ./load-and-push.sh <ACR_NAME> [tag]
# Example: ./load-and-push.sh critavbprdne22

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

ACR_NAME="${1:-}"
if [ -z "$ACR_NAME" ]; then
    echo -e "${YELLOW}Usage: ./load-and-push.sh <ACR_NAME> [tag]${NC}"
    echo "Example: ./load-and-push.sh critavbprdne22"
    exit 1
fi

ACR_LOGIN_SERVER="${ACR_NAME}.azurecr.io"
IMAGE_NAME="ultravox-llm"
IMAGE_TAG="${2:-latest}"
FULL_IMAGE="${ACR_LOGIN_SERVER}/${IMAGE_NAME}:${IMAGE_TAG}"
IMAGE_FILE="${HOME}/ultravox-llm-image.tar.gz"

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}Loading and Pushing Ultravox LLM Image${NC}"
echo -e "${GREEN}========================================${NC}"
echo "ACR: ${ACR_LOGIN_SERVER}"
echo "Image: ${FULL_IMAGE}"
echo ""

if [ ! -f "${IMAGE_FILE}" ]; then
    echo -e "${RED}Error: Image file not found: ${IMAGE_FILE}${NC}"
    echo "Copy ultravox-llm-image.tar.gz to your home directory first."
    exit 1
fi

echo -e "${YELLOW}Logging into ACR...${NC}"
if ! az acr login --name "${ACR_NAME}" 2>/dev/null; then
    echo -e "${YELLOW}az acr login failed, trying docker login...${NC}"
    if [ -n "${ACR_PASSWORD:-}" ]; then
        echo "${ACR_PASSWORD}" | docker login "${ACR_LOGIN_SERVER}" -u "${ACR_NAME}" --password-stdin
    else
        docker login "${ACR_LOGIN_SERVER}" -u "${ACR_NAME}"
    fi
fi

echo -e "${YELLOW}Loading Docker image from tar.gz...${NC}"
gunzip -c "${IMAGE_FILE}" | docker load

echo -e "${YELLOW}Pushing image to ACR...${NC}"
docker push "${FULL_IMAGE}"

TIMESTAMP_TAG="${ACR_LOGIN_SERVER}/${IMAGE_NAME}:$(date +%Y%m%d-%H%M%S)"
docker tag "${FULL_IMAGE}" "${TIMESTAMP_TAG}"
docker push "${TIMESTAMP_TAG}"

echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}Push Complete!${NC}"
echo -e "${GREEN}========================================${NC}"
echo "Image pushed: ${FULL_IMAGE}"
echo "Also tagged: ${TIMESTAMP_TAG}"
echo ""
echo -e "${YELLOW}Next: ./deploy.sh${NC} (or ./deploy.sh --setup-cluster first time)"
echo ""
