#!/bin/sh
# ABOUTME: Launches the Phase 1 server and four lanes as durable launchd jobs (survive agent session ends); idempotent.
cd "$(dirname "$0")/.."
J=experiments/durable_job.sh
$J start p1-server -- experiments/serve_phase1_par4.sh
