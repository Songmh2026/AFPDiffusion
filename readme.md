# need add
Diffusion model-guided discovery of an antifungal peptide that synergizes with caspofungin
need add.
Antifungal peptides offer a potential route to expand the limited antifungal armamentarium, yet generative peptide research has focused predominantly on antibacterial activity, leaving antifungal peptide discovery and its integration with downstream mechanistic comparatively underexplored. Here, we addressed these limitations by integrating diffusion-based peptide generation and experimental validation with mechanistic characterization and mechanism-guided combination therapy. A diffusion-based pipeline generated and computationally prioritized peptide candidates, and experimental screening of the top 20 identified 10 active peptides. AMP10 emerged as the lead based on its broad antifungal spectrum and favorable mammalian-cell compatibility. Mechanistic studies revealed that AMP10 acted through a multistep, lipid-dependent mode of action involving fungal-surface association, membrane depolarization and structural damage. Of note, AMP10 showed strong synergy with caspofungin across multiple Candida species. Caspofungin increased AMP10 accessibility and amplified its membrane-disruptive activity, whereas transcriptomic and genetic data suggest that, following intracellular entry, AMP10 may compromise vesicle-trafficking-dependent adaptation to caspofungin stress. Their combination treatment reduced renal fungal burden and improved survival in a murine model of systemic candidiasis. Together, these findings establish an integrated framework for translating computationally generated antifungal peptides into mechanism-informed combination therapies.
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

Download the data file from [this link]([http://xx.xx.xx](https://drive.google.com/file/d/1Ca8wr94oXE-epMVM1jyBQRrh0TjqPd3G/view?usp=drive_link)) and extract it:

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
