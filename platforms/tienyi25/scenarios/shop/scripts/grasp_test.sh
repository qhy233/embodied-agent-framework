#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/common_robot_env.sh"
python3 grasp/movit_based/vision_grasp_pipeline/grasp_pipeline.py "$@"
