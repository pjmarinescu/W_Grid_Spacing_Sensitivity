#!/bin/bash
#SBATCH --partition=all
#SBATCH --job-name=W_stats_w7_cthrp1_5
#SBATCH --account=incus
#SBATCH --mem=400g
#SBATCH --cpus-per-task=4

source activate basic
/home/pmarin/miniconda3/envs/basic/bin/python dw_dt_stats_by_grid.py >> out.dw_dt_w7_cthrp1_5
