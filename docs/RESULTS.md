# Results from the submitted notebooks

These values are transcribed from saved output cells in `archive/executed/`. They are **historical submitted results**, not results of the reviewed notebooks. No full training run was repeated for this repository review.

## Task 1: MLP versus CNN

| Model | Test accuracy | Parameters | Selected configuration |
|---|---:|---:|---|
| MLP | 57.15% | 8,921,610 | Hidden layers 2048/1024/512; learning rate 0.0003; dropout 0 |
| CNN | 85.02% | 815,018 | Width 32; 3×3 kernels; learning rate 0.001; dropout 0 |

Source: [executed Task 1](../archive/executed/HW3_Task1_MLP_vs_CNN.ipynb). Search used three folds on 20,000 images and selected on the mean of fold-best validation accuracies. The corrected edition separates the final holdout from search and uses final-epoch scores.

## Task 2: larger CNN regularization

| Treatment | Best-validation checkpoint: test accuracy | Final-epoch test accuracy | Reported onset epoch |
|---|---:|---:|---:|
| No explicit regularization | 85.68% | 84.65% | 8 |
| Dropout p=0.3 | 86.03% | 85.48% | 15 |
| Dropout p=0.5 | 86.08% | 86.25% | 15 |
| Weight decay 1e-4 | 84.76% | 83.74% | 9 |
| Weight decay 5e-4 | 84.52% | 83.71% | 7 |
| Dropout p=0.5 + weight decay 5e-4 | 86.51% | 85.99% | 16 |

Source: [executed Task 2](../archive/executed/HW3_Task2_Overfitting.ipynb). The larger CNN has 5,352,778 parameters. Dropout treatments also use convolutional dropout (0.1 or 0.2). Adam's ordinary weight decay is coupled L2; it is not AdamW. Original training curves use online training-mode metrics, so their gaps are not directly comparable to the reviewed edition's clean evaluation curves.

## Task 3: augmentation

| Treatment | Test accuracy |
|---|---:|
| Without augmentation | 84.90% |
| With augmentation | 86.83% |

Source: [executed Task 3](../archive/executed/HW3_Task3_Augmentation.ipynb). The recorded difference is **+1.93 percentage points** for the combined augmentation pipeline. This run used dropout 0.3, whereas Task 1 selected dropout 0.0. Its unaugmented control is therefore the correct within-task comparison; Task 1's CNN is a different configuration. Individual-transform effects cannot be inferred from the combined policy.

## Task 4: hybrid and ablations

| Model | Test accuracy |
|---|---:|
| Full CNN + MLP branches | 83.23% |
| Stem + CNN branch | 84.92% |
| Stem + MLP branch | 81.10% |

Source: [executed Task 4](../archive/executed/HW3_Task4_Hybrid.ipynb). The original file includes two `PermissionError` outputs when saving `task4.json` and a comparison figure. Printed training/evaluation results are present, but this does not establish that those artifacts were successfully written to Drive. Inactive branches inflated the reported ablation parameter counts, and inference timing included subsequent memory instrumentation. Those historical counts/timings should not be used as corrected measurements.

## Scope

All studies use one main initialization seed. Different model sizes, regularization, and training settings prevent interpreting this page as a single controlled leaderboard. See [review notes](REVIEW.md) before drawing cross-task conclusions.
