# NeuroSpeech

**Can a model trained on two EEG sessions tell which word someone imagined in a third?**

In a study by Nieto and colleagues, a participant saw a triangle pointing up, down, right or left and silently repeated *arriba*, *abajo*, *derecha* or *izquierda*. This project uses two seconds of EEG from each trial, starting half a second after the triangle disappeared.

The model got **54 out of 200** right. A random guess would average 50. That four-trial difference looks less convincing once you shuffle the labels and train the model again.

![Histogram of shuffled scores. 282 of 999 shuffled runs reached or exceeded 27 percent.](docs/shuffles.svg)

[Read the pilot](study/README.md) · [Work through the notebook](NeuroSpeech.ipynb) · [Inspect individual predictions](study/predictions.csv) · [Analysis plan](docs/protocol.md)

## Try it

Open **NeuroSpeech.html** from the downloaded project in a browser. Everything runs locally. Use **Results** to select the cell where the prompt was *abajo* and the model picked *arriba*. You can step through all 17 of those errors and compare the EEG with the eye and lip recordings from the same trials.

The notebook walks through the classifier, then lets you remove one frequency band and see what changes in each session. It already contains the output of a complete run.

## Reproduce the results

Python 3.11–3.14 and NumPy are enough. From the project directory on macOS or Linux, run the following commands.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m neurospeech
python -m unittest discover -s tests -v
```

With [uv](https://docs.astral.sh/uv/) installed, the analysis also runs in one command.

```sh
uv run --no-project --python 3.13 --with-requirements requirements.txt python -m neurospeech
```

The command fits the models again and writes the interactive report, predictions, shuffle results and summary to `runs/pilot/`. It uses the included features from real recordings. No separate data download or GPU is needed. If you use VS Code, open the notebook with the same Python environment and select **Run All**. Install the Jupyter extension and ipykernel if prompted.

### Rebuild the features from the original recordings

Review the [OpenNeuro access terms](https://openneuro.org/datasets/ds003626/versions/2.1.2) first. Use the download option only if you can meet those conditions. It downloads the nine version-pinned derivative files for participant 01, approximately 627 MB. The loader checks file sizes, SHA-256 hashes, word codes, event times and session boundaries before calculating features.

```sh
python -m neurospeech --raw data --download --output runs/rebuilt
```

If you already have all nine files in one folder, give its path to `--raw` and omit `--download`. For the files in this project the reader expects the specific FIFF layout in the [manifest](neurospeech/sources.json). It reads the event array as literal bytes and never executes the serialized instructions.

## How the test works

1. Keep each of the three sessions intact. Reserve one session for testing and use the other two for training.
2. Measure log power in four bands on each of 128 channels. Fit the feature scaling and linear ridge model on the training trials.
3. Predict the four word scores for the unseen session. Repeat until every trial has one prediction.
4. Repeat the whole evaluation 999 times with word labels shuffled within each acquisition run.

| Input | Correct | Balanced accuracy | Permutation p |
| --- | ---: | ---: | ---: |
| EEG during imagined speech | 54 / 200 | 27.0% | 0.283 |
| Eye and lip sensors during the same trials | 59 / 200 | 29.5% | 0.091 |
| EEG during separate visualization trials | 59 / 200 | 29.5% | 0.109 |

Only the first row tests the primary question. The other two are descriptive checks. None gives clear evidence of reliable decoding. These are three sessions from one person on one day. A word always had the same directional cue, so even a correct guess could reflect the visual or spatial task. The model only chooses among four known prompts.

## Where to change things

- [Feature extraction](neurospeech/features.py) sets the time window and frequency bands. Changing these requires rebuilding the features.
- [Classifier and permutation test](neurospeech/analysis.py) use the compact feature file. The ridge implementation reuses the feature-dependent projection and refits the targets for every shuffle.
- [Report template](neurospeech/template.html), [styles](neurospeech/report.css) and [controls](neurospeech/report.js) build a single offline file. Run `node tests/report.test.cjs` after generating it to check the report logic with Node 20 or newer.

## Credits

**Analysis project** · Huriel Gonzalez Barcenas

**Recordings and original study** · Nicolás Nieto, Victoria Peterson, Hugo Leonardo Rufiner, Juan Esteban Kamienkowski and Ruben Spies. [Inner Speech, OpenNeuro v2.1.2](https://doi.org/10.18112/openneuro.ds003626.v2.1.2) (CC0). [Thinking out loud, an open-access EEG-based BCI dataset for inner speech recognition](https://doi.org/10.1038/s41597-022-01147-2), Scientific Data 9, 52 (2022).

This repository includes derived features, display traces and analysis outputs. The original EEG and external recording files stay outside Git.
