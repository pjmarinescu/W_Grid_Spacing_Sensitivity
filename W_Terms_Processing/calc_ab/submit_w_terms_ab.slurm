#!/bin/bash

#SBATCH --partition=all
#SBATCH --job-name=ab_PHI2_v2
#SBATCH --account=incus
#SBATCH --mem=350g
#SBATCH --cpus-per-task=8

source activate basic
/home/pmarin/miniconda3/envs/basic/bin/python w_terms_ab_G3.py >> out.ab_PHI2_v2

