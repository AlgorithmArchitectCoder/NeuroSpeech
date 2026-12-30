# Study 01 · Analysis plan

**Question.** Can a model distinguish four prompted Spanish words during silent repetition in a separate recording session of the same person?

This is an exploratory reanalysis, with the plan written before viewing model scores. It is not a prospective registration. The first participant by dataset ID provides a compact pilot. All three sessions took place on one day.

## Primary endpoint

- Freeze the subset at OpenNeuro ds003626 v2.1.2, sub-01, all 200 inner-speech trials. Include all 128 EEG channels. The four classes are arriba, abajo, derecha and izquierda, in that order. Keep one prediction per trial.
- Trial time zero is fixation onset. The visual cue occupies 0.5–1 s, followed by action at 1–3.5 s. Use **1.5–3.5 s**, excluding the cue and the first 0.5 s of action. Coordinates in the FIF header start at −0.5 s relative to cue onset. Use sample indices 384 through 895 inclusive at 256 Hz.
- Extract log spectral power in 4–8, 8–13, 13–30 and 30–40 Hz, upper edges excluded. Average three overlapping 1 s Hann periodograms per channel within a trial. No overlap between trials.
- Fit a multi-output ridge classifier with one-hot targets and intercept. Standardize each feature using only training rows. Fix the ridge penalty to the feature count, equivalently a unit penalty for the linear kernel divided by feature count. Predict the largest score. No tuning, no participant metadata and no time, label or run identifiers in the predictors.
- Hold out each entire session once, train on the other two, then pool predictions. Primary statistic is macro recall (balanced accuracy). All classes have equal total support, so ordinary accuracy is equal. Compare with a 25% uniform guess.
- Shuffle the word labels within each of the six acquisition runs, preserving run-wise class counts. Refit on each of 999 draws with the same folds. One-sided Monte Carlo p = (1 + number of null statistics at least as large as observed) / 1000. Seed 20261230. The exchangeability assumption is that prompt assignment can be permuted inside a run under the null. This is a test about these trials, not a population test.

## Diagnostics

Use the same splits and classifier for (i) bipolar external signals EXG3−4, EXG5−6 and EXG7−8 on the same inner-speech trials and (ii) the EEG from separate visualization trials with the same directional cues. Both are descriptive checks. Use the same within-run shuffle scheme for reference distributions. No selecting a winning analysis. No inference from differences between controls and primary results.

A direction can covary with the visual cue, spatial attention, eye movements and muscle activity. Even strong classification would not identify which process generated it. A weak external control cannot exclude artifacts in EEG. No free-form speech, arbitrary thoughts, clinical use or cross-person conclusions.

## Source

[Nieto et al. (2022), Scientific Data 9, 52](https://doi.org/10.1038/s41597-022-01147-2), Figure 3 and Tables 3–5. [Inner Speech, OpenNeuro 2.1.2](https://doi.org/10.18112/openneuro.ds003626.v2.1.2). This analysis takes timing, trial counts and sample rate from the actual files. The epoch length here is 1,153 samples including the endpoint. The data descriptor also mentions 1,154.
