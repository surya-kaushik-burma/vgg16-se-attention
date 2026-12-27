# VGG16 + Squeeze-and-Excitation Attention

Computer vision experiment by Burma Surya Kaushik (Fall 2026, University of Nebraska at Omaha).

## Experiment

Compare six independent SE channel-attention insertion points in ImageNet-pretrained VGG16. Freeze all original VGG16 weights, retain the original 1,000-output classifier, and train only one new SE block per placement. SE aggregates each channel through global average pooling, uses two dense layers, and scales feature channels with learned sigmoid gates initialized near one.

- Dataset: Imagenette 160-pixel subset, resized to 224×224.
- 300 training images, 120 validation images, balanced across 10 classes.
- Two epochs per variant; batch size 8; Adam 0.0005; seed 42.
- SE reduction ratio 16, minimum hidden width 4.
- Same sampled train and validation files for every placement.

## Recorded results

| Placement | Raw ImageNet top-1 (%) | Conditional 10-way top-1 (%) | Trainable SE params |
|---|---:|---:|---:|
| Baseline | 60.8 | 98.3 | 0 |
| Input | 61.7 | **99.2** | 31 |
| Pool1 | **64.2** | 98.3 | 580 |
| Pool2 | 57.5 | 97.5 | 2,184 |
| Pool3 | 61.7 | 96.7 | 8,464 |
| Pool4 | **64.2** | 98.3 | 33,312 |
| Pool5 | 59.2 | 95.8 | 33,312 |

Raw accuracy compares the top prediction among 1,000 ImageNet classes against the true Imagenette label; conditional accuracy restricts predictions to the 10 Imagenette labels. These are distinct metrics. The best raw accuracy improved by 3.4 percentage points over the rounded baseline; not all attention placements improved performance. This is a small validation subset and a single seed, so it is not evidence of general improvement on full ImageNet.

## Run

Use Python 3.12+ and preferably a GPU environment such as Colab. Downloading the Imagenette archive and pretrained ImageNet weights requires internet access.

```bash
pip install -r requirements.txt
python experiment.py
```

Outputs include the baseline and variant metrics CSV, model summary, four-image prediction comparison, accuracy plot, and feature-map comparisons in `assignment3_results/`.

## Provenance and verification

The source was recovered and reformatted from the supplied final project report; PDF indentation and some presentation code were normalized. It follows the documented experimental design, not a byte-for-byte original file. `recorded_results.csv` transcribes the report's original rounded metrics; it is not produced by a new run. Syntax and pure-NumPy metric logic were tested locally, but full TensorFlow training and the reported results have not been rerun here.

Future work: evaluate additional seeds, larger held-out sets, and confidence intervals; compare other attention designs.
