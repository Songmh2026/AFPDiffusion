# need add

need add.

## Installation

```bash
conda create -n AFPDiffusion python=3.12 -y
conda activate AFPDiffusion
python -m pip install torch==2.9.0  --index-url https://download.pytorch.org/whl/cu128
python -m pip install \
  numpy==1.26.4 \
  pandas==2.2.3 \
  transformers==4.57.1 \
  peft==0.19.1 \
  tqdm==4.67.1 \
  jupyterlab==4.3.4 \
  ipykernel==6.29.5
conda install -c conda-forge -c bioconda cd-hit=4.8.1 -y
```

## Data

Download the data file from [this link](http://xx.xx.xx) and extract it:

```bash
tar xvf data.tar
```

## Usage

Run the notebooks in the following order:

1. `generate.ipynb`: Generate sequences and save them to the `generate` file.
2. `pipeline.ipynb`: Classify sequences, remove consecutive repeated residues, perform CD-HIT deduplication, and rank the results by predicted MIC.

To screen existing sequences, skip the first step, write the sequences to `generate` with one sequence per line, and run `pipeline.ipynb` directly.

## Output

Results are saved in `inference_filter_outputs/`. The main output files are:

- `01_classifier_predictions.csv`: Classification results.
- `03_cdhit_representatives.csv`: Representative sequences after deduplication.
- `04_ranked_by_predicted_mic.csv`: Final results ranked by predicted MIC in ascending order.
- `04_ranked_sequences.seq`: Final sequences, one per line.
