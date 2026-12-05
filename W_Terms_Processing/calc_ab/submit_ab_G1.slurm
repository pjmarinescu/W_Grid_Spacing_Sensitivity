#!/bin/bash

#SBATCH --partition=all
#SBATCH --job-name=calc_ab_9DF_G13
#SBATCH --account=incus
#SBATCH --mem=350g
#SBATCH --cpus-per-task=10

source activate basic
/home/pmarin/miniconda3/envs/basic/bin/python w_terms_ab_G1.py >> out.slurm.ab_reproc_9DF_G13


