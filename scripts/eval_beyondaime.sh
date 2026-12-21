#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)

export TEST_DATASET="['${REPO_ROOT}/eval/beyondaime.parquet']"
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-s2d_opd_eval_beyondaime}

exec bash "${SCRIPT_DIR}/eval.sh" "$@"
