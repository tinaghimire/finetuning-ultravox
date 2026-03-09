#!/bin/bash
# Package k8s manifests and deploy scripts for transfer to jump server.
# Usage: ./package-for-transfer.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_FILE="${SCRIPT_DIR}/ultravox-llm-deploy-package.tar.gz"

echo "Packaging deployment files..."

cd "${SCRIPT_DIR}"
tar -czvf "${OUTPUT_FILE}" \
    k8s/ \
    load-and-push.sh \
    deploy.sh

echo ""
echo "Created: ${OUTPUT_FILE}"
echo ""
echo "Transfer to jump server along with ultravox-llm-image.tar.gz"
echo ""
echo "Files included:"
tar -tzf "${OUTPUT_FILE}"
echo ""
