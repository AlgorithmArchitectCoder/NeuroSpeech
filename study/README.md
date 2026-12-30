# Four imagined words, three sessions

**Huriel Gonzalez Barcenas**
Independent analysis of public recordings by Nieto and colleagues

The first thing I wanted to know was whether a classifier could tell *arriba*, *abajo*, *derecha* and *izquierda* apart after a break in recording. I chose the first participant in the dataset and used all three sessions. The participant saw a direction cue and repeated the word silently. Each prediction came from a model trained on the other two sessions.

## Four more correct guesses than expected

The EEG classifier got 54 of 200 trials right. With four equally common words, random guessing averages 50. Shuffling the labels within runs produced 54 or more correct guesses in 282 of 999 repeats. The one-sided permutation p-value was 0.283. This result gives little evidence that the classifier could reliably distinguish the words.

| Session held out | Training trials | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| 1 | 120 | 20 / 80 | 25.00% |
| 2 | 120 | 23 / 80 | 28.75% |
| 3 | 160 | 11 / 40 | 27.50% |
| Pooled | | **54 / 200** | **27.00%** |

## Why *arriba* caught my attention

The classifier got *arriba* right 22 times, more than twice as often as *abajo*. It also guessed *arriba* on 40 trials when the cue was something else. Of the 62 times it picked *arriba*, only 22 were correct. That changes how I’d interpret its apparently strong showing on one word.

| Prompt ↓ / Guess → | Arriba | Abajo | Derecha | Izquierda | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Arriba | **22** | 8 | 12 | 8 | 44% |
| Abajo | 17 | **9** | 14 | 10 | 18% |
| Derecha | 14 | 12 | **12** | 12 | 24% |
| Izquierda | 9 | 15 | 15 | **11** | 22% |

## Could movement give away the answer?

Eye and lip sensors recorded alongside the EEG gave 59 correct guesses out of 200. So did EEG recorded in a separate task where the participant visualized a direction. Both results were 29.5%. These checks use different inputs and the five-hit difference is small. They cannot tell us whether the EEG classifier relied on movement. The visualization trials also show why a directional task makes it hard to separate language from spatial attention.

## What I’d do next

Freeze this model and repeat the analysis on participants 02–10. For each person, keep whole sessions apart and report their result even if it lands below chance. Treat people as the units of comparison. These three sessions came from a single day, so we still don’t know whether performance would hold up tomorrow.

### Files

- [Analysis plan](../docs/protocol.md) gives the timing, features, splits and test statistic.
- [Predictions](predictions.csv) has 600 rows across three analyses. A row identifies the session, run, original one-based epoch, prompt, guess and four uncalibrated scores.
- [Shuffle scores](null.csv) and [metrics](metrics.json) give the reference distributions and the observed results.
- `pilot.npz` contains calculated features, trial IDs, word codes, channel names and a low-resolution replay for the explorer. The 128-channel feature matrix is separate from the eight-channel replay.

### Source

N. Nieto, V. Peterson, H. L. Rufiner, J. E. Kamienkowski and R. Spies (2022). [Inner Speech, version 2.1.2](https://doi.org/10.18112/openneuro.ds003626.v2.1.2), OpenNeuro, CC0. [Study design and data description](https://doi.org/10.1038/s41597-022-01147-2). The original team collected and preprocessed the recordings. NeuroSpeech uses their de-identified data for a secondary analysis.
