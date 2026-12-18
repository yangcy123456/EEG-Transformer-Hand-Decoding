# EEG-Transformer Hand Decoding

[中文](README.md) · [Reproduction guide](docs/reproduction.md) · [Paper map](docs/paper-map.md)

This undergraduate research project at Shanghai University investigates whether EEG can distinguish left and right hand opening and closing. A separate public experiment uses two-class motor imagery with synchronized eye tracking. The virtual hand plays back offline predictions. No physical robot or real-time controller was tested.

## Quick start

Use Python 3.12 in a fresh environment. Run from the repository root. Keep data and all outputs outside the checkout.

~~~bash
python -m pip install .
python -B scripts/eeg.py doctor
python -B scripts/eeg.py smoke all --output ../hand-check
python -B -m unittest discover -s tests -v
python -B scripts/eeg.py report figures --output ../hand-charts
~~~

For the tested minimal installation, install your platform's PyTorch first, run `python -m pip install -r environments/windows-py312.txt`, then `python -m pip install --no-deps braindecode==1.8.1`. The model adapter imports the necessary ATCNet modules from that wheel. Historical training used a specific CUDA nightly. Different builds can change the results.

### Fixed results and fresh retraining

The aggregate tables in `results/aggregate` preserve the fixed results used in the third draft. Fresh retraining writes new checkpoints and predictions to a separate working directory and does not overwrite them. With the same input manifest, session split and seeds 17, 23 and 29, replayed historical weights produced identical class labels. Raw ATCNet test accuracy was unchanged. Complete front-end test accuracy changed from 74.51% to 74.56% and macro F1 from 0.74503 to 0.74552. These small differences arise from GPU floating-point paths, library versions and training nondeterminism, and must not be interpreted as an algorithmic gain. The public test sessions had been seen during historical method development, so these are exploratory cross-session results for seen participants. The complete row-wise comparison is in [`public_retrain_comparison.csv`](results/aggregate/public_retrain_comparison.csv). The paper continues to cite the fixed third-draft results.

## Reproduce the public comparison

Obtain S01.zip through S31.zip from the [GuttmannFlury2025 record](https://doi.org/10.5281/zenodo.18970793). Place the archives in a sibling folder named mi-zips. The full run expects an NVIDIA GPU with CUDA and BF16 support. Use a new output folder for each independent run.

~~~bash
python -B scripts/eeg.py prepare public --archives ../mi-zips --output ../mi-run --workers 4
python -B scripts/eeg.py controls public --output ../mi-run
python -B scripts/eeg.py train public --output ../mi-run
python -B scripts/eeg.py verify public --output ../mi-run
python -B scripts/eeg.py replay public --output ../mi-run
python -B scripts/eeg.py report public --output ../mi-run
~~~

Use `resume public` instead of `train public` after an interruption. Verification checks saved evidence without updating it. Replay runs inference from checkpoints. Synthetic examples never count as evidence.

## Interpretation

The public split has 1,240 training, 600 validation and 680 test trials. Test participants were seen in training and those sessions had been examined during earlier development. Validation selected the front end without eye supervision (73.56% validation, 74.31% test). The complete front end achieved 74.51% against 72.11% for raw ATCNet. The participant-bootstrap interval for the difference spans zero.

For the separate four-class study, 130 trials from six people were evaluated with leave-one-participant-out splits. Under the same basic preprocessing, S0 logistic regression achieved 34.62%, S1 achieved 22.56% and S7 achieved 27.69%. An additional 224 high-amplitude trials served only as a stress test. The two-class task cannot establish four-class performance.

## Data and rights

The self-collected EEG is private. The archive excludes real recordings, trial-level predictions, participant indices and weights. For methodological questions contact project lead Yang Chenyi at [2176975366@qq.com](mailto:2176975366@qq.com). Contact does not imply data access. All rights to original code are reserved. No open-source license is granted. See [third-party notices](THIRD_PARTY_NOTICES.md) and [citation metadata](CITATION.cff).
