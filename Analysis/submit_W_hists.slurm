#!/bin/bash

#SBATCH --partition=all
#SBATCH --job-name=W_hist
#SBATCH --account=incus
#SBATCH --mem=100g
#SBATCH --cpus-per-task=2

source activate basic
/home/pmarin/miniconda3/envs/basic/bin/python W_Hists.py >> out.w_hists

