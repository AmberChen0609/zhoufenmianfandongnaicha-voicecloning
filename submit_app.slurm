#!/bin/bash
#SBATCH --job-name=zhfmf_app
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a16:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%j_zhfmf_app.out
#SBATCH --error=logs/%j_zhfmf_app.err

source /opt/apps/python-envs/week07/bin/activate
export HF_HOME=/opt/shared/model-cache
export HF_HUB_OFFLINE=1

# Change to YOUR assigned port (student01=7861 ??student50=7910)
export GRADIO_SERVER_PORT=7867

mkdir -p logs
echo "=== Group ZhouFenMianFan Voice Cloning Demo ==="
echo "Node: $(hostname)  |  Job: $SLURM_JOB_ID  |  Port: $GRADIO_SERVER_PORT"
echo "Tunnel: ssh -N -L ${GRADIO_SERVER_PORT}:localhost:${GRADIO_SERVER_PORT} studentXX@aaillm.eduhk.hk"

cd ~/ProjectCode/groups/Group_ZhouFenMianFan
python app.py
