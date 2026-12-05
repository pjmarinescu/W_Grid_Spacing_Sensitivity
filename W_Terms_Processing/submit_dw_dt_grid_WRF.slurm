#!/bin/bash

#SBATCH --partition=all
#SBATCH --job-name=W_5ms_cthr_WRFT_hyd4
#SBATCH --account=incus
#SBATCH --mem=400g
#SBATCH --cpus-per-task=4

source activate basic
/home/pmarin/miniconda3/envs/basic/bin/python dw_dt_stats_by_grid_WRF.py >> out.5ms_cthr_WRFT_SIO1

