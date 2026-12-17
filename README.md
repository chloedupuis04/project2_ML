# Data Composition and Compute Allocation for Efficient Language Model Training

EPFL – CS-433 Machine Learning, Project 2 (2026)

**Authors:** Chloé Dupuis, Adrien Perrini and Lise Gillin

AI was used to formulate this readme 
## 1. Project Overview

In this project, we investigate how training data composition
and computational budget allocation affect language model
performance under a fixed budget of 3 × 10¹⁸ FLOPs.

Our experiments focus on:

- Pretraining data mixture optimization.
- Supervised fine-tuning (SFT) data mixture optimization.
- Rank invariance and transferability across training scales.
- Computational budget allocation.
- Architecture-specific SFT mixture optimization.
- Dynamic pretraining data mixtures.

Our final model achieves a validation score of **32.72%**,
using **98.62%** of the available computational budget.

The original documentation of the provided framework is
available in [README_framework.md](README_framework.md).

## 2. Final Model and Results

Our final model is a depth-14 language model trained from scratch,
using an optimized pretraining mixture and an architecture-specific
SFT mixture.

### Model configuration

| Parameter | Value |
|---|---:|
| Model depth | 14 |
| Model width | 896 |
| Context length | 1024 |
| Vocabulary size | 32768 |
| Pretraining iterations | 4936 |
| Global batch size | 512 |
| SFT iterations | 16 |

### Pretraining mixture

| Dataset | Proportion |
|---|---:|
| FineWeb | 0% |
| FineMath (16 shards) | 70% |
| CodeParrot | 30% |

### SFT mixture

| Dataset | Weight |
|---|---:|
| GSM8K | 4 |
| MBPP | 8 |
| TinyGSM | 0.5 |

### Final performance

| Benchmark | Accuracy |
|---|---:|
| Arithmetic | 87.50% |
| GSM8K Easy | 10.88% |
| Python Math | 27.00% |
| MBPP Easy | 5.49% |
| **Overall validation score** | **32.72%** |
| Computational budget used | 98.62% |

The final model corresponds to `d14full_opt_r01`.

The evaluation results are available in
[results/d14_full_budget/d14full_opt_r01.json](results/d14_full_budget/d14full_opt_r01.json).

The official evaluation of the submission package is available in
[logs/reproduction/eval_submission-5348613.log](logs/reproduction/eval_submission-5348613.log).

## 3. Repository Structure

The repository is organized as follows:

| Directory / File | Description |
|---|---|
| `configs/` | Dataset configurations, pretraining mixtures and SFT configurations. |
| `data/` | Validation datasets provided by the framework. |
| `logs/` | Training, data preparation and evaluation logs. |
| `nanochat/` | Core language model and training implementation. |
| `results/` | Evaluation results, model outputs and experimental figures. |
| `runs/` | Shell scripts used to launch and reproduce experiments. |
| `scripts/` | Training, evaluation, data preparation and analysis scripts. |
| `solvers/` | Official evaluation solver. |
| `tasks/` | Dataset and evaluation task definitions. |
| `tokenizer/` | Tokenizer files. |
| `tikmix/` | Dynamic pretraining mixture experiments, configurations, results and reproduction instructions. |
| `difficulty_filters.py` | Custom filters used for exploratory difficulty-based SFT experiments. |
| `my_filters.py` | Custom data selection filters used during SFT mixture experiments. |
| `README_framework.md` | Original documentation of the provided framework. |

The `results/` and `logs/` directories are organized by experiment.
We retain the results of exploratory experiments, including those
that were not selected for the final model, for reproducibility.

## 4. Installation and Setup

The project uses Python 3.10 or later and `uv` for dependency
management. GPU training requires a CUDA-compatible NVIDIA GPU.

### Clone the repository

```bash
git clone https://github.com/chloedupuis04/project2_ML.git
cd project2_ML
```

### Install dependencies

```bash
uv sync --frozen --extra gpu
source .venv/bin/activate
```

### Set the data and checkpoint directory

```bash
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"
```

This directory is used to store downloaded datasets, tokenizers,
model checkpoints and generated evaluation results.

For training on a computing cluster, `NANOCHAT_BASE_DIR` can
be set to a scratch directory with sufficient storage space.

Our experiments were conducted on the EPFL SCITAS computing
cluster.

For additional installation instructions and hardware requirements,
see [README_framework.md](README_framework.md).

## 5. Reproducing the Final Model

The complete training pipeline of our final model is implemented
in [runs/experiment.sh](runs/experiment.sh).

To reproduce the final model from scratch, run the following
commands from the root of the repository:

```bash
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat_reproduction"
export NPROC=1

bash runs/experiment.sh
```

We recommend using a fresh `NANOCHAT_BASE_DIR` to avoid reusing
datasets or checkpoints from previous experiments.

The script automatically performs the following steps:

1. Installation of the required dependencies.
2. Download and preparation of the training datasets.
3. Tokenizer training.
4. Pretraining of the depth-14 model using the optimized mixture.
5. Supervised fine-tuning using the selected SFT mixture.
6. Evaluation on the validation suite.
7. Creation of the submission package.

The resulting submission package is stored in `submission/`.

### Evaluation of the submission package

To evaluate the generated submission package using the official
evaluation procedure, run:

```bash
python -m scripts.evaluate --submission submission/
```

### Compute verification

To verify the FLOP accounting implementation, run:

```bash
python -m scripts.check_flops
```

### Reproduction logs

We tested the complete pipeline from scratch. The corresponding
training and evaluation logs are available in
[logs/reproduction/](logs/reproduction/).

A discrepancy between the original model's validation score and
the score obtained when retraining it from scratch was observed.
This is discussed in Section 7.


## 6. Reproducing the Experiments

The following sections describe the scripts, configurations and
results associated with each experiment.

The training scripts in `runs/` were designed for the EPFL SCITAS
cluster using Slurm. Hardware settings and local paths may need
to be adapted when running these experiments on another system.

The analysis scripts require NumPy, SciPy and Matplotlib.
If these packages are not already installed, run:

```bash
uv pip install numpy scipy matplotlib
```
### 6.1 Pretraining Mixture Optimization

We use small proxy models to investigate the effect of pretraining
data composition and predict an optimal mixture of FineWeb,
FineMath and CodeParrot.

The main files associated with this experiment are:

| File / Directory | Description |
|---|---|
| `configs/data/regmix.json` | Dataset configuration. |
| `configs/mixtures/regmix.csv` | Pretraining mixtures investigated. |
| `runs/d8mixtures.sh` | Training of depth-8 proxy models. |
| `runs/d10mixtures.sh` | Training of depth-10 proxy models. |
| `runs/d10_aftersft_pretrain_opt_check.sh` | Additional SFT experiments on depth-10 proxy models. |
| `scripts/regmix.py` | Regression-based mixture optimization and analysis. |
| `runs/d12regmix.sh` | Evaluation of selected mixtures at depth 12. |

The corresponding results and logs are available in:

- `results/d8_proxies/`
- `results/d10_proxies/`
- `results/d12_short/`
- `logs/d8mixtures/`
- `logs/d10mixtures/`
- `logs/d10_aftersft_pretrain_opt_check/`
- `logs/d12regmix/`

### 6.2 SFT Mixture Optimization

Starting from a fixed pretrained depth-12 model, we investigate
different SFT datasets, repetition weights and dataset sizes
to identify a more effective SFT mixture.

| File / Directory | Description |
|---|---|
| `configs/sft/grid.txt` | SFT configurations investigated. |
| `configs/data/sft_extra.json` | Additional SFT dataset configurations. |
| `runs/sftsweep.sh` | SFT mixture experiments. |
| `my_filters.py` | Custom filter for selecting shorter GSM8K problems. |

The corresponding results and logs are available in:

- `results/d12_short_sft_sweep/`
- `logs/sftsweep/`

The selected SFT configuration is subsequently used in the
computational budget allocation experiments.

### 6.3 Rank Invariance and Transferability

We investigate whether the ranking of pretraining mixtures is
preserved across different model depths and training durations.
We also evaluate whether the mixture predicted by RegMix remains
competitive at larger training scales.

| File / Directory | Description |
|---|---|
| `configs/mixtures/regmix.csv` | Pretraining mixtures. |
| `runs/rank_invariance.sh` | Training and evaluation of the selected mixtures across configurations. |
| `scripts/rank_invariance_analysis.py` | Spearman correlation and optimality gap analysis. |
| `results/rank_invariance/` | Evaluation results. |
| `results/d8_proxies/sft_baseline/` | Reference results for the depth-8 proxy models. |
| `logs/rank_invariance/` | Training and evaluation logs. |

To reproduce the analysis and generate the corresponding figures
from the stored results, run:

```bash
python scripts/rank_invariance_analysis.py
```

The generated figures are saved in `results/rank_invariance/`:

- `spearman_correlation.pdf`
- `optimality_gap.pdf`
```

### 6.4 Computational Budget Allocation

Using the optimized pretraining and SFT mixtures, we investigate
the trade-off between model size and training duration under
a fixed computational budget.

We compare models with depths 8, 10, 12, 14, 16 and 20,
adjusting the number of pretraining iterations to respect
the computational budget.

| File / Directory | Description |
|---|---|
| `configs/data/coarse_grid.json` | Dataset configuration. |
| `runs/coarse_grid.sh` | Training and evaluation across model depths. |
| `scripts/plan_budget.py` | Computational budget planning. |
| `scripts/coarse_grid_analysis.py` | Comparison of model performance across depths. |
| `results/coarse_grid/` | Evaluation results for each model depth. |
| `logs/coarse_grid/` | Training and evaluation logs. |

To reproduce the analysis and generate the corresponding figure
from the stored results, run:

```bash
python scripts/coarse_grid_analysis.py
```

The generated figure is saved as
`results/coarse_grid/score_vs_depth.pdf`.

Among the investigated configurations, depth 14 achieves the
highest observed validation score and is selected for further
SFT mixture optimization.

### 6.5 Depth-14 SFT Optimization

Following the computational budget allocation experiments,
we select depth 14 and further optimize the SFT mixture
for this architecture.

Starting from a fixed pretrained depth-14 model, we investigate
different SFT configurations and repeat selected experiments
to assess training variability.

| File / Directory | Description |
|---|---|
| `configs/data/d12_m16.json` | FineMath dataset configuration with 16 shards. |
| `configs/sft/grid.txt` | SFT configurations. |
| `runs/d14full.sh` | Pretraining of the depth-14 model. |
| `runs/sftsweep.sh` | SFT mixture experiments. |
| `results/d14_full_budget/` | Evaluation results and model outputs. |
| `logs/d14full/` | Pretraining logs. |
| `logs/sftsweep/` | SFT training and evaluation logs. |

The best observed configuration uses the SFT mixture
`gsm8k:4,mbpp:8,tinygsm:0.5`.

The selected checkpoint, `d14full_opt_r01`, achieves a validation
score of 32.72% and is used for the final submission.


### 6.6 Dynamic Mixture Optimization

We also investigate whether dynamically adapting the pretraining
data mixture during training can improve downstream performance.

The implementation, configurations, evaluation results and
reproduction instructions are organized in the `tikmix/` directory.

| Directory | Description |
|---|---|
| `tikmix/01_proxy_transfer/` | Offline mixture optimization using d8 proxies and transfer to d14 models. |
| `tikmix/02_native_finemath/` | Native dynamic mixture optimization on d14 models using FineMath. |
| `tikmix/03_native_finemath16/` | Follow-up experiments using FineMath-16 to match the data used in our static experiments. |

For detailed experimental configurations and reproduction
instructions, see:

- [Dynamic mixture experiments](tikmix/README.md)
- [Reproduction instructions](tikmix/REPRODUCTION.md)

The final FineMath-16 experiments could not be fully verified
before submission due to maintenance of the Kuma cluster.


### 6.7 Additional Exploratory Experiments

We also investigate whether selecting SFT samples according to
their difficulty can improve downstream performance.

We compare easy and moderate subsets of GSM8K, MBPP and TinyGSM
while maintaining approximately the same number of training
tokens across configurations.

| File / Directory | Description |
|---|---|
| `difficulty_filters.py` | Difficulty-based sample selection. |
| `configs/data/difficulty_selection.json` | Dataset configurations for difficulty-based selection. |
| `runs/prepare_difficulty.sh` | Preparation of the filtered datasets. |
| `runs/difficulty_sft.sh` | SFT experiments using the filtered datasets. |
| `scripts/difficulty_token_counts.py` | Token count analysis. |
| `results/difficulty/` | Evaluation results and token counts. |

These experiments are exploratory and were not used to select
the final model.

## 7. Reproducibility Limitations

The validation score of 32.72% obtained with our final checkpoint
was confirmed using the official evaluation procedure on the
submission package.

However, when reproducing the complete training pipeline from
scratch, we obtained a substantially lower validation score.

| Experiment | Validation score |
|---|---:|
| Original final model | 32.72% |
| Reproduced model | 15.65% |
| Reproduced model with repeated SFT (run 2) | 16.07% |
| Reproduced model with repeated SFT (run 3) | 16.50% |

We verified that the recorded training configurations, dataset
fingerprints and tokenizer were identical between the original
and reproduced models. Moreover, the pretraining and SFT
validation losses were very similar.

The relatively small differences between the three SFT runs
starting from the same reproduced pretrained checkpoint suggest
that the discrepancy may originate during pretraining.

However, further experiments would be necessary to identify
its exact cause.

The scripts used for these verification experiments are:

- `runs/reproduce.sh`: complete reproduction from scratch.
- `runs/reproduce_sft.sh`: additional SFT runs starting from
  the reproduced pretrained checkpoint.
- `runs/evaluate_submission.sh`: official evaluation of the
  submission package.

The corresponding logs are available in:

- `logs/reproduction/reproduce-5343483.log`
- `logs/reproduction/sft-5348446.log`
- `logs/reproduction/eval_submission-5348613.log`

We retain these scripts and logs to ensure transparency regarding
the reproducibility of our results.

### Model checkpoint availability

The original submission package was generated and successfully
evaluated before the submission deadline.

Due to maintenance of the EPFL Kuma cluster, we are currently
unable to retrieve the package. Subject to approval from the
teaching team, it will be made available in the
[GitHub Releases](https://github.com/chloedupuis04/project2_ML/releases)
section as soon as access is restored.

## 8. Authors and Acknowledgments

This project was conducted as part of the CS-433 Machine Learning
course at EPFL in 2026.

**Authors:**

- Chloé Dupuis
- Adrien Perrini
- Lise Gillin

We thank the CS-433 teaching team for providing the project
framework, datasets and evaluation tools.

Our implementation builds upon the provided Build Your Own LLM
framework, based on nanochat.

The computational experiments were conducted using the EPFL
SCITAS computing infrastructure.






