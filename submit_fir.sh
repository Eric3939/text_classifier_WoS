#!/bin/bash
#SBATCH --gres=gpu:h100:1       # Request GPU "generic resources"
# #SBATCH --gres=gpu:1       # Request GPU "generic resources"

#SBATCH --cpus-per-task=16  # Cores proportional to GPUs: 6 on Cedar, 16 on Graham.
#SBATCH --mem=32000M       # Memory proportional to GPUs: 32000 Cedar, 64000 Graham.
#SBATCH --time=8:00:00
#SBATCH --mail-user=yitao.sun@mail.mcgill.ca
#SBATCH --mail-type=ALL
#SBATCH --account=def-jch
# #SBATCH --account=rrg-arbeltal


# module load python/3.12.4 # In Narval, I use python/3.12.4      all the packages installed using pip must be installed with python/3.12.4
module load python
# source ../../venv_torch/bin/activate      # fir
# source ../../bien410/bien410/bin/activate   # narval
source ../../bien410/bien410/bien410/bin/activate   # fir

python a4_3_yl1.py


