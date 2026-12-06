# Mars Terrain Segmentation with CNNs

Semantic segmentation of Mars rover imagery using convolutional neural networks. The project focuses on pixel-level identification of four terrain classes: **soil, bedrock, sand, and large rock**, supporting visual analysis of the Martian surface.

## Goal

Develop and train a terrain segmentation model in PyTorch to identify different Martian terrain types and evaluate its ability to support rover navigation and environmental perception.

## Dataset

The project uses AI4MARS Curiosity NavCam images and terrain masks.

## Project workflow

Open [Terrain_Segmentation.ipynb](Terrain_Segmentation.ipynb) to check the project. It contains the workflow from model definitions and data preparation to training, validation, and results comparison. All project code is included in the notebook.

## Current stage

Data preparation, CNN hyperparameter tuning, skip-connection comparisons, and final internal-test evaluation are complete. The Random Forest baseline and CNNs use the same fixed 100-image validation subset and the same 2,385 internal-test images. Accuracy counts labeled pixels only and ignores label 255.

The standard-skip CNN was selected using validation accuracy. It reached 84.56% on validation and 80.34% on the full internal-test split. The Random Forest reached 46.32% on the same test split. No skip and compressed skip reached 81.38% and 81.62%, respectively. Test results are reported without changing the validation-selected model.

Training curves, final comparisons, and three CNN prediction examples are saved in the notebook. The remaining work is the final report.

Data and saved models are kept locally and are not included in Git.

## Repository structure

```text
README.md                           Project overview and current stage
.gitignore                          Files excluded from Git
Terrain_Segmentation.ipynb           Main project workflow and saved outputs
data/                               Local data, validation checks, and split files
  raw/msl/ncam/                     Original Curiosity NavCam images and masks
  filtered_samples.json             Image/mask pairs retained after filtering
  prepared_splits.json              Frozen train, validation, and internal-test splits
  validation_random_100.json         Fixed random 100-image validation subset
  prepared_cnn/                     Prepared training crops and validation/test tiles
outputs/                            Local models, checkpoints, histories, and results
  random_forest_run1/                Fitted Random Forest and validation results
  cnn_default_20epochs/              Default CNN run
  cnn_initial_epochs_50/             Initial epoch-count trial
  cnn_initial_batch_16/              Initial batch-size trial
  cnn_initial_lr_0005/               Initial learning-rate trial
  cnn_model4_lr0005_50epochs/        Matched no-skip, standard-skip, and compressed-skip runs
  final_evaluation/                 Frozen model selection and full internal-test results
    model_selection.json            Selected checkpoints, settings, and source hashes
    internal_test/                  Results for the Random Forest and all three CNNs
      standard/report_examples/     Three input/true-label/prediction figures for the report
```

Other files in `data/` contain earlier validation checks and subset records. Other CNN folders in `outputs/` contain earlier saved runs. They are kept locally for reference.
