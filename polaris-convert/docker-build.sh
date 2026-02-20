#!/bin/bash
set -e
cd "$(dirname "$0")/.."

DOCKER=${DOCKER:-docker}
$DOCKER build -f polaris-convert/Dockerfile -t polaris-convert .

echo ""
echo "Build complete. Run with:"
echo "  $DOCKER run --rm -p 8000:80 polaris-convert"
echo ""
echo "Then open http://localhost:8000"
