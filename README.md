# TIDMAD
Code repository for TIDMAD: TIme series dataset for discovering Dark Matter with Ai Denoising.<br>__TL;DR:__  TIDMAD is the first dataset and benchmark from a dark matter physics experiment, providing ultra-long time series data and comprehensive tools that enable machine learning models to directly advance the fundamental physics search for dark matter.

[Paper Pre-Print](https://arxiv.org/abs/2406.04378)

[Hugging Face Data](https://huggingface.co/datasets/jessicafry/TIDMAD)

[NeurIPS Spotlight Paper](https://neurips.cc/virtual/2025/poster/121748)

## Download Data
The TIDMAD dataset can be downloaded using the `download_data.py` script provided in this GitHub repository. This script runs without any external dependencies. Data downloading is achieved by generating a series of wget commands and executing them in a Linux environment. `download_data.py` has the following arguments:
* `--output_dir -o`: Destination directory where the file will be downloaded, default: current working directory.
* `--cache -c` Which OSDF cache location should be used to download data. Options includes [NY/NorCal/SoCal/Director(default)]:
  * NY: New York
  * NorCal: Sunnyvale
  * SoCal: San Diego
  * Director: automatically find the fastest cache location based on user's location.
     * **WARNING:** Director cache is sometimes unstable. We recommend switching to a different cache if the download fails.
* `--train_files -t`: Number of training files to download, must be an integer between 0 and 20, default 20.
* `--validation_files -v`: Number of validation files to download, must be an integer between 0 and 20, default 20.
* `--science_files -s`: Number of science files to download, must be an integer between 0 and 208, default 208.
* `-f, --force`: Directly proceed to download without showing the file size and asking the confirmation question.
* `-sk, --skip_downloaded`: Skip the file that has already exist at --output_dir
* `-w, --weak`: Download the weak signal version of training and validation files. In this version, the injected signal is 1/5 the amplitude of the normal version. This is a more challenging denoising task. Note that the normal version has a file range 0000-0019, while the weak version has a file range of 0020-0039.
* `-p, --print`: Print out all wget commands instead of actually executing the download commands.

Alternatively, you can use the `filelist.dat` file, which contains the wget commands to download the entire dataset (except the weak signal version).

## Dataset Composition:
The dataset includes 248 files (288 if the weak signal version is included), all in HDF5 format. Dataset composition is specified in `TIDMAD_croissant.json`. The dataset is partitioned into three subsets:
1. Training Dataset: `abra_training_00{##}.h5` where ## varies from 00 to 19
   * Each training `.h5` file has the following format:<br><img width="274" alt="abra_training_structure" src="images/abra_training.png">
2. Training Dataset: `abra_validation_00{##}.h5` where ## varies from 00 to 19
   * Each validation `.h5` file has the following format:<br><img width="279" alt="abra_validation_structure" src="images/abra_validation.png">
2. Science Dataset: `abra_science_0{###}.h5` where ### varies from 000 to 207
   * Each science `.h5` file has the following format:<br><img width="273" alt="abra_science_structure" src="images/abra_science.png">
   * For science files, there are no injected fake signal therefore only 1 channel is present

**Caveat:** Due to a hardware condition, the size of channel0001 and channel0002 time series in a few training and validation files are not identical. This does not affect the sample-to-sample correspondence between the two channels except in the last few time samples. To get around this, we recommend only using the first 2,000,000,000 samples in both channels for all files (i.e. `ch01_time_series = ch01_time_series[:2000000000]`).

## Model Training and Benchmarking:
<br>![dataflow](images/tidmad_dataflow_git.png)
<br>
TIDMAD users could follow the procedure below to reprocued the result in our paper:
1. Run `python download_data.py` script to download all datasets
2. Set up the required environment using `python setup.py install`
3. Train 3 deep learning models by running `python train.py -d [directory] -m [model]`
   * `[directory]` is where all the training files are downloaded to in step 1
   * `[model]` is the deep learning model to train, user should choose from `[fcnet/punet/transformer/wavenet/rnn]`.
   * Note: for each deep learning model, 4 files will be produced due to Frequency Splitting discussed in the paper. (i.e. for `-m fcnet` there will be 4 files including `FCNet_0_4.pth`, `FCNet_4_10.pth`, `FCNet_10_15.pth`, `FCNet_15_20.pth`)
   * Alternatively, user could choose to run `python train_nosplit.py -d [directory] -m [model]` where Frequency Splitting is not applied. In this case, only one `.pth` file will be produced  (i.e. for `-m wavenet`, only one file `WaveNet_0_20.pth` will be produced).
4. Run `python inference.py -d [directory] -m [model]` to produced denoised time series file in `.h5` format
   * `[directory]` is where all the validation files are downloaded to in step 1.
   * For each validation file `abra_validation_00{##}.h5`, a denoised validation file `abra_validation_denoised_[model]_00{##}.h5` will be generated. Please note that the denoised validation file will also be saved at `[directory]`.
   * `[model]` is the denoising algorithm to run inference over, user should choose from `[mavg/savgol/fcnet/punet/transformer/wavenet/rnn]`. If user choose one of `[fcnet/punet/transformer/wavenet/rnn]`, the trained model file in `.pth` format must be present at current working directory. These `.pth` file can be generated following step 3 or downloaded directly.
5. Run `python benchmark.py -d [directory] -m [model]`
   * `[directory]` is where all the validation files are downloaded to in step 1.
   * `[model]` is the denoising algorithm used in step 4, user should choose from `[none/mavg/savgol/fcnet/punet/transformer/wavenet/rnn]`. `none` calculates the denoising score for raw SQUID time series without any denoising. If any model other than `none` is chosen, user must make sure that the corresponding `abra_validation_denoised_[model]_00{##}.h5` was successfully produced in step 4.
   * `python benchmark.py` has additional arguments, including:
       * `-c --coarse`: calculate coarse denoising score instead of fine denoising score
       * `-p --parallel`: parallelize the runing of the score calculation script
       * `-w, --num_workers`: maximum number of workers allowed for the parallel processing 
6. Run `python process_science_data.py -d [directory] -m [model]` to generate the denoised time series over the 208 science files provided.
   * `[directory]` is the directory of the input files. The file names should match the downloaded, raw science data files. Do not edit science file names.
   * `[model]` is one of the five deep learning models developed: `punet`, `fcnet`, `transformer`, `wavenet`, `rnn`
   * **Note** the corresponding `.pth` files must be in the same directory as the `process_science_data.py` program.
   * The denoised science data will be outputed with the following file names:
       * `denoised_[PUNet/FCNet/Transformer]_[0/4/10/15]_[4/10/15/20]ph_file_[0000-0207].h5`
7. Run `python brazilband.py [path] [files] [output file name (no extention)] --level coarse --v` to generate dark matter limit in `[outpt].csv` and brazil band plot in `[output].png`.
    * `brazilband.py` has arguments including:
       *   `[path]` is the pathway to all of the input files listed in the `txt` file.
       *   `[files]` is either the `.txt` file containing all of the `.h5` file names. Or, if psd averaging has been done, the `.npy` file containing `[freq, pwr]`.
       *   `[out]` is the file name for output brazil band plot. Plot will be saved as `[out].png`. Data will be saved at `[out].csv`. If input file type is `.txt` the average psd will be saved in `[out].npy`.
       *   `--level` is either 'coarse' or 'fine' for coarse or full axion mass points. Standard is 'coarse'.
       *   `--v` for verbose option for logger and error messages.
8. Run `AxionPhoton_TIDMAD.ipynb` to produce the global Dark Matter Limit plot. This Jupyter notebook utilizes the plotting tools from [AxionLimits](https://github.com/cajohare/AxionLimits) along with a specific plotting function `PlotFuncs_TIDMAD.py` for this project.
   * **Note**: the denoised `.csv` files generated by step 7 must placed in the `limit_data` folder. The variable `denoised_ABRA_limit_file` in the jupyter notebook must be changed accordingly.
   * You must have `AxionPhoton_TIDMAD.ipynb`, `PlotFuncs_TIDMAD.py`, and `limit_data` (along with all of its contents) in the same directory for this script to run.

## Paper Abstract
Dark matter makes up approximately 85\% of total matter in our universe, yet it has never been directly observed in any laboratory on Earth as of today. The origin of dark matter is one of the most important questions in contemporary physics, and a convincing detection of dark matter would be a Nobel-Prize-level breakthrough in fundamental science. The ABRACADABRA experiment was meticulously designed to search for dark matter. Although it has not yet made a discovery, ABRACADABRA has produced several dark matter search result widely endorsed by the physics community. The experiment generates ultra-long time-series data at a rate of 10 million samples per second, where the dark matter signal, if exist, would manifest  itself as a sinusoidal oscillation mode within the ultra-long time series. In this paper, we present a comprehensive data release from the ABRACADABRA experiment including three key components: a ultra-long time series dataset divided into training, validation, and dark matter search subsets; a carefully-designed denoising score for direct model benchmarking; and a complete analysis framework which yield a community-standard dark matter search result suitable for publication in a physics journal. Our data release enables core AI algorithms to directly produce physics results thereby advancing fundamental science.

## License
Both the TIDMAD dataset and the associated software in this repository are licensed under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license

---

# Project Additions

Everything below this line was added on top of the original TIDMAD repository. The original instructions above are unchanged.

## Overview

| File | What it does |
| --- | --- |
| `train_validate_punet.py` | Trains PUNet, denoises the matching validation files, and scores them in one run |
| `train_validate_fcnet.py` | Same pipeline for FCNet (the `AE` model in `network.py`) |
| `train_validate_rnn.py` | Same pipeline for the RNN (`RNNSeq2Seq` in `network.py`) |
| `train_wavenet.py` | Trains WaveNet without frequency splitting and can resume from a checkpoint |
| `wavenet_batch_inference.py` | Denoises validation files with a WaveNet checkpoint |
| `report_1_visualizations.ipynb` | Bar chart of fine and coarse scores by band, read from `results/scores.csv` |
| `results/scores.csv` | Shared score table that every `train_validate_*` script updates |
| `outputs/punet_output/csv/scores.csv`, `outputs/fcnet_output/csv/scores.csv` | Per-model copies of the scores |
| `images/first_scores_plot.png` | Saved output of the visualization notebook |

## Train, Validate, and Score: `train_validate_[punet/fcnet/rnn].py`

These three scripts run steps 3–5 of the original pipeline (train → inference → benchmark) in a single command for one model.

```
python train_validate_punet.py [train_dir] [valid_dir] [file_range] [options]
python train_validate_fcnet.py [train_dir] [valid_dir] [file_range] [options]
python train_validate_rnn.py   [train_dir] [valid_dir] [file_range] [options]
```

**Arguments**
* `train_dir`: folder that holds `abra_training_00{##}.h5`.
* `valid_dir`: folder that holds `abra_validation_00{##}.h5`.
* `file_range` (optional): inclusive file numbers such as `10-15`. If you leave it out, the script runs the four frequency bands `0-3`, `4-9`, `10-14`, and `15-19` one after another and writes a score row for each.
* `--output_dir, -o`: where models, denoised files, and the per-model score CSV go. Defaults: `outputs/punet_output`, `outputs/fcnet_output`, `outputs/rnn_output`.
* `--seed`: RNG seed, default `42`. Each band uses `seed + band start`. All three scripts use the same seed, so every model trains on the same randomly chosen windows and the scores are directly comparable.
* `--scores_csv`: shared score table, default `results/scores.csv`. Each run replaces only its own model's rows and keeps the other models' rows.
* `--infer_batch` (RNN only): windows per inference batch, default `25`. Lower it if the GPU runs out of memory.

**What happens in a run**
1. **Training:** follows `train.py` (40,000-sample segments, a random 1/10 of the windows per file, a new Adam optimizer for every file, learning rate 5e-4). A new network starts at each frequency-split boundary (0, 4, 10, 15) that falls inside the range.
   * PUNet and RNN are classifiers trained with `FocalLoss1D` on 256 ADC classes.
   * FCNet is a regression model trained with `SmoothL1Loss`. Its output is rounded and clipped to 0–255. Each FCNet has about 323M parameters, so finished networks are moved to the CPU between uses to free GPU memory.
2. **Models saved:** to `[output_dir]/[PUNet/FCNet/RNN]_[start]_[end].pth`. These names match what `inference.py` loads.
3. **Inference:** each validation file is denoised into `[output_dir]/abra_validation_denoised_[punet/fcnet/rnn]_00{##}.h5`.
4. **Scoring:** fine and coarse denoising scores are computed with the same formula as `benchmark.py`, using float64 throughout so a tiny noise floor isn't rounded to zero and the SNR doesn't come out as infinity.
5. **Results:** written to `[output_dir]/csv/scores.csv` and merged into the shared `results/scores.csv`, with the columns `Model, Band, Segment Size, FS, Parameters, Fine Score, Coarse Score`.

**Requirements:** a CUDA GPU (the scripts exit if none is found). The RNN is slow to train because its LSTM steps through all 40,000 samples of each window in order.

**Examples**
```
python train_validate_punet.py training validation          # all four bands
python train_validate_fcnet.py training validation 0-19     # one network per split, scored together
python train_validate_rnn.py   training validation 10-15 --infer_batch 5
```

## WaveNet: `train_wavenet.py` and `wavenet_batch_inference.py`

These are early WaveNet scripts and don't follow the `train_validate_*` layout yet.

**`train_wavenet.py`** is a modified copy of `train.py`. It takes the same arguments (`-d`, `-m`, `-w`). Run it with `-m wavenet`. Differences from `train.py`:
* No frequency splitting: one network is trained on files 0–19 and saved as `WaveNet_0_20.pth`.
* Training file `0001` is skipped because it's corrupted.
* After each file, it saves the weights, optimizer state, and next file number to `wavenet_progress.pth`. If that checkpoint exists when the script starts, training picks up from the saved file.
* A single Adam optimizer is kept across files instead of a new one per file.

```
python train_wavenet.py -d [training_dir] -m wavenet
```

**`wavenet_batch_inference.py`** loads `wavenet_progress.pth` and denoises validation files 4–19 into `abra_validation_denoised_wavenet_test_00{##}.h5`. It takes no arguments yet, so before you run it, be aware that:
* The validation folder is hardcoded (`/home/bscruz/teams/d02/validation/`). Change `source` to point at your own data.
* Only the first 100,000,000 samples (10 seconds) of each file are processed. That's enough for a quick check, not for a full benchmark run.
* The output names end in `_wavenet_test_`, so rename them to `abra_validation_denoised_wavenet_00{##}.h5` before you run `benchmark.py -m wavenet` on them.

## Score Visualization: `report_1_visualizations.ipynb`

This notebook reads `results/scores.csv` and draws a grouped bar chart of fine and coarse scores for each band and each model. The saved output is `images/first_scores_plot.png`.

<img width="600" alt="first_scores_plot" src="images/first_scores_plot.png">

**Note:** the colors in the notebook are set only for PUNet and FCNet. Once RNN rows are in `results/scores.csv`, add `("RNN", "Fine Score")` and `("RNN", "Coarse Score")` entries to the `colors` dict, otherwise the plotting cell raises a `KeyError`.
