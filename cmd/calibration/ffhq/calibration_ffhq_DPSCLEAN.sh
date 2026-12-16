#!/bin/bash -l

################# Part-1 Slurm directives ####################
## Working dir
## SBATCH -D /path/to/this/repository
## Environment variables
#SBATCH --export=ALL
## Output and Error Files
#SBATCH -o job-%j.output
#SBATCH -e job-%j.error
## Job name
#SBATCH -J gpu-test
## Run time: "hours:minutes:seconds", "days-hours"
#SBATCH --time=24:00:00
## Memory limit (in megabytes). Total --mem or amount per cpu --mem-per-cpu
#SBATCH --mem-per-cpu=65536
## GPU requirements
#SBATCH --gres gpu:1
## Specify partition
#SBATCH -p gpu

################# Part-2 Shell script ####################
#===============================
#  Activate Flight Environment
#-------------------------------
source "${flight_ROOT:-/opt/flight}"/etc/setup.sh

#==============================
#  Activate Package Ecosystem
#------------------------------
flight env activate conda@base
conda activate simca  # the environment created in README.md

#===========================
#  Create results directory
#---------------------------
RESULTS_DIR="$(pwd)/${SLURM_JOB_NAME}-outputs/${SLURM_JOB_ID}"
echo "Your results will be stored in: $RESULTS_DIR"
mkdir -p "$RESULTS_DIR"

#===============================
#  Application launch commands
#-------------------------------
# Customize this section to suit your needs.

echo "Executing job commands, current working directory is $(pwd)"

# === Box Inpainting === #

python3 calibration.py \
--model_config configs_ffhq/model_config.yaml \
--diffusion_config configs_ffhq/diffusion_config_50.yaml \
--task_config configs_ffhq/task_configs/box_inpainting/inpainting_config_bdps_clean.yaml \
--calibration backward \
--calibration_data datasets/ffhq/calibration \
--N_sample 100 \
--batch_size 10;

python3 calibration.py \
--model_config configs_ffhq/model_config.yaml \
--diffusion_config configs_ffhq/diffusion_config_500.yaml \
--task_config configs_ffhq/task_configs/box_inpainting/inpainting_config_bdps_clean.yaml \
--calibration backward \
--calibration_data datasets/ffhq/calibration \
--N_sample 100 \
--batch_size 10;

python3 calibration.py \
--model_config configs_ffhq/model_config.yaml \
--diffusion_config configs_ffhq/diffusion_config_1000.yaml \
--task_config configs_ffhq/task_configs/box_inpainting/inpainting_config_bdps_clean.yaml \
--calibration backward \
--calibration_data datasets/ffhq/calibration \
--N_sample 100 \
--batch_size 10;

# === Random Inpainting === #

python3 calibration.py \
--model_config configs_ffhq/model_config.yaml \
--diffusion_config configs_ffhq/diffusion_config_50.yaml \
--task_config configs_ffhq/task_configs/random_inpainting/inpainting_config_bdps_clean.yaml \
--calibration backward \
--calibration_data datasets/ffhq/calibration \
--N_sample 100 \
--batch_size 10;

python3 calibration.py \
--model_config configs_ffhq/model_config.yaml \
--diffusion_config configs_ffhq/diffusion_config_500.yaml \
--task_config configs_ffhq/task_configs/random_inpainting/inpainting_config_bdps_clean.yaml \
--calibration backward \
--calibration_data datasets/ffhq/calibration \
--N_sample 100 \
--batch_size 10;

python3 calibration.py \
--model_config configs_ffhq/model_config.yaml \
--diffusion_config configs_ffhq/diffusion_config_1000.yaml \
--task_config configs_ffhq/task_configs/random_inpainting/inpainting_config_bdps_clean.yaml \
--calibration backward \
--calibration_data datasets/ffhq/calibration \
--N_sample 100 \
--batch_size 10;

# === Super-Resolution === #

python3 calibration.py \
--model_config configs_ffhq/model_config.yaml \
--diffusion_config configs_ffhq/diffusion_config_50.yaml \
--task_config configs_ffhq/task_configs/super_resolution/super_resolution_config_bdps_clean.yaml \
--calibration backward \
--calibration_data datasets/ffhq/calibration \
--N_sample 100 \
--batch_size 10;

python3 calibration.py \
--model_config configs_ffhq/model_config.yaml \
--diffusion_config configs_ffhq/diffusion_config_500.yaml \
--task_config configs_ffhq/task_configs/super_resolution/super_resolution_config_bdps_clean.yaml \
--calibration backward \
--calibration_data datasets/ffhq/calibration \
--N_sample 100 \
--batch_size 10;

python3 calibration.py \
--model_config configs_ffhq/model_config.yaml \
--diffusion_config configs_ffhq/diffusion_config_1000.yaml \
--task_config configs_ffhq/task_configs/super_resolution/super_resolution_config_bdps_clean.yaml \
--calibration backward \
--calibration_data datasets/ffhq/calibration \
--N_sample 100 \
--batch_size 10;

# === Gaussian Deblurring === #

python3 calibration.py \
--model_config configs_ffhq/model_config.yaml \
--diffusion_config configs_ffhq/diffusion_config_50.yaml \
--task_config configs_ffhq/task_configs/gaussian_deblur/gaussian_deblur_config_bdps_clean.yaml \
--calibration backward \
--calibration_data datasets/ffhq/calibration \
--N_sample 100 \
--batch_size 10;

python3 calibration.py \
--model_config configs_ffhq/model_config.yaml \
--diffusion_config configs_ffhq/diffusion_config_500.yaml \
--task_config configs_ffhq/task_configs/gaussian_deblur/gaussian_deblur_config_bdps_clean.yaml \
--calibration backward \
--calibration_data datasets/ffhq/calibration \
--N_sample 100 \
--batch_size 10;

python3 calibration.py \
--model_config configs_ffhq/model_config.yaml \
--diffusion_config configs_ffhq/diffusion_config_1000.yaml \
--task_config configs_ffhq/task_configs/gaussian_deblur/gaussian_deblur_config_bdps_clean.yaml \
--calibration backward \
--calibration_data datasets/ffhq/calibration \
--N_sample 100 \
--batch_size 10;

# === Motion Deblurring === #

python3 calibration.py \
--model_config configs_ffhq/model_config.yaml \
--diffusion_config configs_ffhq/diffusion_config_50.yaml \
--task_config configs_ffhq/task_configs/motion_deblur/motion_deblur_config_bdps_clean.yaml \
--calibration backward \
--calibration_data datasets/ffhq/calibration \
--N_sample 100 \
--batch_size 10;

python3 calibration.py \
--model_config configs_ffhq/model_config.yaml \
--diffusion_config configs_ffhq/diffusion_config_500.yaml \
--task_config configs_ffhq/task_configs/motion_deblur/motion_deblur_config_bdps_clean.yaml \
--calibration backward \
--calibration_data datasets/ffhq/calibration \
--N_sample 100 \
--batch_size 10;

python3 calibration.py \
--model_config configs_ffhq/model_config.yaml \
--diffusion_config configs_ffhq/diffusion_config_1000.yaml \
--task_config configs_ffhq/task_configs/motion_deblur/motion_deblur_config_bdps_clean.yaml \
--calibration backward \
--calibration_data datasets/ffhq/calibration \
--N_sample 100 \
--batch_size 10;