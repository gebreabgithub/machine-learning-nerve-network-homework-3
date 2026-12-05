# Machine Learning & Neural Networks — Homework 3

The four original CIFAR-10 assignment notebooks are stored in the `tasks` folder. Their code, saved outputs, and metadata are unchanged from the supplied files.

## Repository structure

```text
.
├── README.md
└── tasks/
    ├── HW3_Task1_MLP_vs_CNN.ipynb
    ├── HW3_Task2_Overfitting.ipynb
    ├── HW3_Task3_Augmentation.ipynb
    └── HW3_Task4_Hybrid.ipynb
```

## Tasks

| Notebook | Topic |
|---|---|
| [Task 1 — MLP vs CNN](tasks/HW3_Task1_MLP_vs_CNN.ipynb) | Model comparison, cross-validation, hyperparameter search, and interpretability |
| [Task 2 — Overfitting](tasks/HW3_Task2_Overfitting.ipynb) | Larger CNN, overfitting analysis, dropout, and weight decay |
| [Task 3 — Augmentation](tasks/HW3_Task3_Augmentation.ipynb) | Image transformations and comparison with and without augmentation |
| [Task 4 — Hybrid](tasks/HW3_Task4_Hybrid.ipynb) | CNN–MLP hybrid architecture and branch comparisons |

## Running the notebooks

1. Open a notebook in Google Colab and select a GPU runtime.
2. Mount Google Drive using the notebook's setup cell.
3. Set `DATA_PATH` to your CIFAR-10 archive or extracted dataset and set `OUT_DIR` to your results folder.
4. Run the cells in order. Use the same `OUT_DIR` across notebooks.

Run Task 1 before Task 4: Task 4 reads `task1_final.json` for its baseline comparison. Task 3 includes a CNN configuration that can be adjusted to match the configuration selected in Task 1.

The notebooks retain their original Google Drive paths and recorded outputs, including existing execution errors. Dataset files and separately generated artifacts are not included in this repository.
