#!/bin/bash

#SBATCH --partition=all
#SBATCH --job-name=ab_G2_9Df_MEDPHI2_redo
#SBATCH --account=incus
#SBATCH --mem=250g
#SBATCH --cpus-per-task=3

source activate basic
/home/pmarin/miniconda3/envs/basic/bin/python w_terms_ab_G2.py >> ./stdout/out.slurm.ab_G2_9Df_MEDPHI2_redo


