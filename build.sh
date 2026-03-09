#!/bin/bash
# Build Docker image for Ultravox LLM (Hausa) and save as tar.gz for transfer to jump server.
# Usage: ./build.sh <ACR_NAME> [tag]
# Example: ./build.sh critavbprdne22

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

ACR_NAME="${1:-}"
if [ -z "$ACR_NAME" ]; then
    echo -e "${YELLOW}Usage: ./build.sh <ACR_NAME> [tag]${NC}"
    echo "Example: ./build.sh critavbprdne22"
    exit 1
fi

ACR_LOGIN_SERVER="${ACR_NAME}.azurecr.io"
IMAGE_NAME="ultravox-llm"
IMAGE_TAG="${2:-latest}"
FULL_IMAGE="${ACR_LOGIN_SERVER}/${IMAGE_NAME}:${IMAGE_TAG}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_FILE="${SCRIPT_DIR}/ultravox-llm-image.tar.gz"

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}Building Ultravox LLM Docker Image${NC}"
echo -e "${GREEN}========================================${NC}"
echo "ACR: ${ACR_LOGIN_SERVER}"
echo "Image: ${FULL_IMAGE}"
echo ""

echo -e "${YELLOW}Building Docker image (this may take a while)...${NC}"
docker build \
    --platform linux/amd64 \
    -t "${FULL_IMAGE}" \
    .

echo -e "${YELLOW}Saving image as tar.gz...${NC}"
docker save "${FULL_IMAGE}" | gzip > "${OUTPUT_FILE}"

FILE_SIZE=$(ls -lh "${OUTPUT_FILE}" | awk '{print $5}')

echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}Build Complete!${NC}"
echo -e "${GREEN}========================================${NC}"
echo "Image: ${FULL_IMAGE}"
echo "Saved to: ${OUTPUT_FILE}"
echo "Size: ${FILE_SIZE}"
echo ""
echo -e "${YELLOW}Next steps:${NC}"
echo "1. Run: ./package-for-transfer.sh"
echo "2. Open Bastion tunnel and scp ultravox-llm-image.tar.gz and ultravox-llm-deploy-package.tar.gz to jump server"
echo "3. On jump server: ./load-and-push.sh ${ACR_NAME} then ./deploy.sh"
echo ""
