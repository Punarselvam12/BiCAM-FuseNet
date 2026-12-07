# BiCAM-FuseNet

**Bidirectional Cross-Attention Multimodal Fusion Network for multilabel thoracic observation classification from chest radiographs and radiology reports.**

## 1. Overview

This research implementation combines a grayscale chest radiograph with the Findings and Impression sections of its corresponding report. It uses a frozen Clinical Bidirectional Encoder Representations from Transformers (ClinicalBERT) backbone, a Bidirectional Long Short-Term Memory (BiLSTM) network, a Vision Transformer (ViT) with residual convolutional positional encoding, bidirectional cross-attention and adaptive gated fusion. The prediction head produces 14 independent logits, converted to probabilities using sigmoid. Uncertain and missing annotations are masked during training and evaluation.

```mermaid
flowchart TD
 I[Chest radiograph] --> V[Patch embedding and residual positional encoding]
 V --> T[Vision Transformer]
 R[Radiology report] --> B[ClinicalBERT]
 B --> L[BiLSTM]
 T --> C[Bidirectional cross-attention]
 L --> C
 C --> G[Token alignment and adaptive gated fusion]
 G --> H[Pooling and multilabel prediction]
```

## 2. Repository structure

```text
bicam/                 Modular implementation
  config.py            Hyperparameters and ablation switches
  data.py              Dataset indexing, preprocessing and synthetic pairs
  model.py             Encoders, cross-attention, gating and masked loss
  metrics.py           Masked multilabel metrics
  training.py          Optimization, checkpoints and evaluation
  baselines.py         Compact baseline-style implementations
  interpretability.py  Gate summaries, Grad-CAM, attention and token attribution
  figures.py           Plotting utilities
notebooks/             Output-cleared original Colab implementation
run.py                 Command-line experiment runner
plot_results.py        Aggregate metrics and figures
requirements.txt       Python dependencies
tests/                 Unit tests
.github/workflows/     Continuous integration
CITATION.cff           Citation metadata template
```

## 3. Installation

Python 3.10–3.12 is recommended; Python 3.11 is selected for continuous integration. A CUDA-compatible GPU is recommended for full training. CPU execution is suitable for small smoke tests. Install a compatible PyTorch/torchvision pair for the target hardware if the default pip wheels are unsuitable.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pytest -q
```

Dependency ranges are proposed compatibility constraints, not a verified lockfile. Record `pip freeze` and hardware details after a successful run.

## 4. Quick start (no clinical data)

```bash
python run.py --samples 64 --epochs 1 --budget 0
python plot_results.py --runs runs/synthetic --output figures/synthetic
```

The default mode generates synthetic image/report pairs and uses a small randomly initialized BERT model with a toy vocabulary. It tests the computational pipeline, not clinical performance. The fast preset reduces model width, depth, input size and training duration. Runtime depends on hardware; the training budget does not include all evaluation and initialization time.

For Google Colab, open `notebooks/BiCAM_FuseNet_Colab.ipynb`, select a GPU runtime, edit Settings, and run all cells. Saved outputs were removed to prevent stale results from being mistaken for new runs.

## 5. Real dataset access

Use credentialed access through PhysioNet:
- MIMIC-CXR: https://physionet.org/content/mimic-cxr/2.0.0/
- MIMIC-CXR-JPG: https://physionet.org/content/mimic-cxr-jpg/2.0.0/

Complete the required training, credentialing and Data Use Agreement. Obtain the JPG images, reports, official split, CheXpert annotations and metadata independently. No clinical records are distributed here.

```text
data/mimic-cxr-jpg/2.0.0/
  mimic-cxr-2.0.0-split.csv.gz
  mimic-cxr-2.0.0-chexpert.csv.gz
  mimic-cxr-2.0.0-metadata.csv.gz
  files/pXX/pXXXXXXXX/sXXXXXXXX/<dicom_id>.jpg
data/mimic-cxr-reports/
  files/pXX/pXXXXXXXX/sXXXXXXXX.txt
```

The implementation joins by patient and study identifiers and uses official train/validate/test partitions. Default filtering retains PA/AP frontal views; use `--all-views` to retain all views. The official dataset-wide image counts are not necessarily the counts after filtering. Check file completeness and actual split counts before reporting results.

## 6. Preprocessing and targets

Images are converted to grayscale, center-cropped, resized, scaled to [0,1] and normalized using supplied mean and standard deviation. Training alone uses horizontal flips and rotations up to 10 degrees. The notebook's final statistics cell estimates normalization from a training subset; run it before training and enter the resulting values. Default 0/1 statistics are placeholders, not measured dataset statistics.

Reports are parsed into Findings and Impression, tokenized with WordPiece, and truncated with priority given to Impression. Padding and attention masks standardize sequence length. The 14 target labels in code order are Atelectasis, Cardiomegaly, Consolidation, Edema, Enlarged Cardiomediastinum, Fracture, Lung Lesion, Lung Opacity, No Finding, Pleural Effusion, Pleural Other, Pneumonia, Pneumothorax and Support Devices. Positive/negative labels are valid; uncertain (-1) and missing labels are excluded. Pathology-only metrics omit No Finding and Support Devices.

## 7. Full configuration

| Parameter | Full | Fast |
|---|---:|---:|
| Image size | 224 | 128 |
| Patch size | 16 | 16 |
| Embedding width | 768 | 256 |
| Maximum report tokens | 512 | 128 |
| Vision Transformer layers | 6 | 2 |
| Attention heads | 8 | 4 |
| Residual positional blocks | 2 | 1 |
| BiLSTM hidden size per direction | 384 | 128 |
| Cross-attention layers | 2 | 1 |
| Feed-forward width | 2048 | 512 |
| Batch size | 16 | 32 |
| Learning rate | 2e-5 | 3e-4 |
| Maximum epochs | 50 | 3 |
| Early stopping patience | 5 | 2 |
| Dropout | 0.1 | 0.1 |
| Weight decay | 0.01 | 0.01 |
| Seed | 42 | 42 |

AdamW optimization, linear warm-up, gradient clipping at 1.0, validation-loss checkpoint selection and optional CUDA mixed precision are implemented. The real text backbone is `emilyalsentzer/Bio_ClinicalBERT` and requires model access on first use.

## 8. Training on real data

After computing training normalization statistics, substitute the actual values for MEAN and STD below (these are placeholders, not literal arguments):

```bash
python run.py --real --full --jpg-root data/mimic-cxr-jpg/2.0.0 --reports-root data/mimic-cxr-reports --mean MEAN --std STD --output runs/real
```

Omit `--full` for a reduced experiment. Use separate output directories for different settings and data modes. Never mix synthetic and real metrics. The default full configuration may require substantial GPU memory and training time.

## 9. Ablations and comparisons

Use `--ablation` with one of: `full`, `no_bilstm`, `sinusoidal_pe`, `unidirectional`, `no_gated_fusion`, `early_fusion`, `late_fusion`, `image_only`, `text_only`. The unidirectional variant retains text-to-image attention; the no-gate variant uses concatenation.

Use `--baseline convirt`, `medvill`, `biovil` or `mehr_attn` for compact baseline-style models. These are adapted implementations, not verified reproductions of official pretrained systems. Use the same split, preprocessing and metric policy for comparisons. `--all` executes all variants sequentially. Example:

```bash
python run.py --ablation image_only --samples 64 --epochs 1 --budget 0
python run.py --all --samples 64 --epochs 1 --budget 0 --output runs/synthetic_comparison
```

## 10. Evaluation and outputs

Each run writes `config.json`, `history.json`, `best.pt`, `test_metrics.json` and `test_predictions.npz`. Metrics include macro/micro area under the receiver operating characteristic curve, macro/micro F1, valid-label accuracy, sensitivity and specificity. Accuracy is annotation-level, not exact-match study accuracy. Undefined class metrics may be NaN and are excluded from macro averages where applicable. The threshold defaults to 0.5.

```bash
python plot_results.py --runs runs/synthetic_comparison --output figures/comparison
```

The plotting script expects a completed `full` run and generates performance comparisons, per-class AUC, ablation charts when available, gate contribution summaries and learning curves. Figures are saved at 300 dpi. The notebook additionally provides example Grad-CAM, cross-attention maps and permutation-based token attribution. Gate and attention summaries are descriptive, not causal explanations.

## 11. Reproducibility and limitations

- Use the official patient split and check all pairwise patient intersections.
- Record dataset version, view filter, normalization, seed, package versions and hardware.
- Report only measured outputs from actual runs; no manuscript performance values are bundled.
- CheXpert labels are derived from reports, which are also model inputs. This creates semantic target overlap even with patient-disjoint splits. Results describe post-report classification, not independent image diagnosis or prospective clinical validation.
- Synthetic data cannot establish clinical effectiveness. Baseline adaptations require further validation against official implementations.
- This package was extracted from the supplied notebook; full training and clinical-data reproduction have not been independently verified.

## 12. Privacy, licensing and citation

Do not upload credentialed data, reports, patient identifiers, prediction arrays, checkpoints or patient-level visualizations to a public repository. Review derived artifacts under the applicable data agreement. This repository is for research, not clinical deployment. No software license is asserted because the rights holder has not specified one; select an appropriate license before public distribution. Replace the generic contributor in `CITATION.cff` with verified author names and add the repository URL/DOI when available.

## 13. Upload to GitHub

Create an empty repository named `BiCAM-FuseNet` on GitHub. Extract the archive, enter its root folder, and run:

```bash
git init
git add .
git status
git commit -m "Initial BiCAM-FuseNet research implementation"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/BiCAM-FuseNet.git
git push -u origin main
```

Replace YOUR-USERNAME with the actual account name. Inspect staged files before committing. Alternatively upload the extracted files through GitHub's Add file interface, retaining directory structure. Do not upload the ZIP as the sole repository file.

