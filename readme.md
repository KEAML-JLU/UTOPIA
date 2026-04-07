## UTOPIA
This repository contains the official implementation of the paper **"Unsupervised Cross-Domain Few-Shot Graph Classification with Optimal Transport and Mixup"**. Here we provide several datasets for reproducibility.

## Datasets
### Download & Setup
The datasets used in this project can be obtained from the **[AdapterGNN](https://github.com/Lucius-lsr/AdapterGNN)** project resources.
1.  Download the datasets and place them in the `/data/chem_dataset/` directory
2.  Ensure the dataset includes the following graph classification benchmarks:
    *   `zinc_standard_agent`
    *   `bace`
    *   `hiv` 
    *   `tox21`
    *   `muv`
    *   `clintox`
    *   `sider`


## Quick Start
You can run the following the command to run the  UTOPIA
```bash
python train/train.py --dataset bace --nshot 5 --ot_num 20 --times 5 --gpu_id 0
python train/train.py --dataset bace --nshot 10 --ot_num 50 --times 5 --gpu_id 0
```
You can change the --dataset to aminer to train another dataset, such as hiv,tox21,muv,clintox,sider.
# UTOPIA
