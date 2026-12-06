# Mars Terrain Segmentation with CNNs

Semantic segmentation of Mars rover imagery using convolutional neural networks. The project focuses on pixel-level identification of four terrain classes: **soil, bedrock, sand, and large rock**, supporting visual analysis of the Martian surface.

## Goal

Develop and train a terrain segmentation model in PyTorch to identify different Martian terrain types and evaluate its ability to support rover navigation and environmental perception.

## Dataset

The project uses AI4MARS Curiosity NavCam images and terrain masks.

The source is the [NASA AI4MARS dataset page](https://data.nasa.gov/dataset/ai4mars-a-dataset-for-terrain-aware-autonomous-driving-on-mars), which links to the dataset download. This project uses `ai4mars-dataset-merged-0.6`. The raw files are preserved locally.

## Project workflow

Open [Terrain_Segmentation.ipynb](Terrain_Segmentation.ipynb) to check the project. It contains the workflow from model definitions and data preparation to training, validation, and results comparison. All project code is included in the notebook.

## Current stage

Data preparation, CNN hyperparameter tuning, skip-connection comparisons, and final internal-test evaluation are complete. The Random Forest baseline and CNNs use the same fixed 100-image validation subset and the same 2,385 internal-test images. Accuracy counts labeled pixels only and ignores label 255.

The standard-skip CNN was selected using validation accuracy. It reached 84.56% on validation and 80.34% on the full internal-test split. The Random Forest reached 46.32% on the same test split. No skip and compressed skip reached 81.38% and 81.62%, respectively. Test results are reported without changing the validation-selected model.

Training curves, final comparisons, and three CNN prediction examples are saved in the notebook. The project is still in progress. The final report, selection and discussion of report figures, and submission remain to be completed.

Raw data, prepared arrays, saved models, and generated result files are kept locally and are not included in Git. The notebook includes its saved figures and outputs. The two frozen split files below are allowed in Git so another person can use the same image groups and validation subset.

## Data and Git

The local Curiosity NavCam data is about 5.78 GiB across 71,351 files. The prepared CNN inputs use about 72.78 GiB. The largest raw file is about 0.50 MiB, but some prepared arrays and the saved Random Forest are larger than GitHub's 100 MiB file limit. GitHub also enforces a 2 GB push limit and recommends keeping repositories small. See [GitHub file limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github) and [repository limits](https://docs.github.com/en/repositories/creating-and-managing-repositories/repository-limits).

`.gitignore` allows `data/prepared_splits.json` and `data/validation_random_100.json`. Include these two files when committing the project. Raw images and masks, prepared arrays, older validation records, and `outputs/` stay excluded. Excluding a file from Git does not remove it from the local project. All existing data, figures, checkpoints, and results are kept.

## Running the notebook from a fresh copy

The saved notebook outputs can be viewed without rerunning training. To regenerate the workflow, download the data manually and train new local models. Saved weights and prepared inputs are not supplied by a Git clone.

1. Use a Jupyter Python environment with PyTorch, NumPy, scikit-learn, Pillow, and Matplotlib. The completed runs used Python 3.12.7, PyTorch 2.6.0 with CUDA 12.4, NumPy 1.26.4, scikit-learn 1.5.1, Pillow 10.4.0, and Matplotlib 3.9.2. A CUDA GPU is used for CNN training when available. The Random Forest uses the CPU.
2. Download and extract the merged dataset version 0.6 from the dataset source above. Copy its `msl/ncam/` folder into `data/raw/msl/ncam/`, keeping the original filenames and subfolders. Keep the original extraction separately. The required paths are:

   ```text
   data/raw/msl/ncam/images/edr/       Curiosity NavCam JPG images
   data/raw/msl/ncam/labels/train/     Crowdsourced terrain PNG masks
   data/raw/msl/ncam/labels/test/      Original expert masks, kept separate
   ```

   The internal-test split in this project comes from the command-separated training-label pool in `prepared_splits.json`. It is not the dataset's expert test masks. The frozen manifest checks image and mask contents; a different dataset version may not match.
3. Keep `data/prepared_splits.json` and `data/validation_random_100.json` from this repository. They define 11,129 training, 2,385 validation, and 2,385 internal-test images, with 100 fixed validation images used for model selection. They preserve the exclusion of all-unlabeled pairs and both conflicting annotations. Use these files to reproduce the reported split instead of creating another allocation.
4. Open the notebook from the project folder. For a fresh run without saved models, set the Section 1 options below. Both forest paths must refer to the same new run folder; the model file will be created during fitting.

   ```python
   RUN_DATA_PREPARATION = False  # Reuse the supplied frozen manifest.
   RUN_RF_TRAINING = True
   RUN_RF_VALIDATION = True
   RUN_CNN_TRAINING = True
   RF_OUTPUT = PROJECT_DIRECTORY / "outputs/random_forest_run1"
   RF_MODEL_TO_LOAD = RF_OUTPUT / "model.pkl"
   ```

5. In the prepared-data cell, set `PREPARE_CNN_DATA = True` and keep `PREPARED_EPOCHS = 50`. Run from the top to prepare the training crops and validation/test tiles. Allow about 80 GiB for the copied NavCam data, prepared arrays, and local model outputs, in addition to the downloaded archive and original extraction. Completed preparation is reused when its settings match.
6. In the Section 7 settings cell, keep `STAGE = "default"` and set `RUN_INITIAL_TUNING = True`. Run the notebook cells in order to train the default CNN, the three independent parameter trials, Model 4, and the matched skip configurations. Each run saves its history and checkpoints locally. Completed runs are reused; incomplete run folders are not overwritten.
7. After training and validation-based selection are finished, set `RUN_INTERNAL_TEST = True` in Section 9. Run Section 9 and Section 9.1 to save full internal-test scores and the three prediction figures. Do not use test scores to choose another model or tune settings. GPU training can produce different numerical results even with the recorded seed.

These are fresh-copy instructions. On the existing project with saved runs, keep fitting and training switches off and reuse the saved results. If only the prepared inputs are missing, enable `PREPARE_CNN_DATA` without enabling model fitting. Do not delete or overwrite existing data, figures, or model folders to follow these steps. The notebook is currently saved with preparation, fitting, CNN training, initial tuning, and test execution off.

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
