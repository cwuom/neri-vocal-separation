# Less damage to the accompaniment at the same cost: the `nvs-p-v5` vocal separation model

Technical report, version 1.0, 22 December 2026. Code, track lists, logs and raw results are in this repository; the weights are in the release [vocal-separation-v4](https://github.com/cwuom/NeriPlayer/releases/tag/vocal-separation-v4).

## Abstract

A karaoke mode plays the song minus its vocals. What the listener hears is therefore the error of the separator, laid bare in the accompaniment. Our previous on-device model, `nvs-p-v4`, had two audible faults: held piano, guitar and string notes became weaker and fluttered while someone sang, and the treble of the accompaniment went dull on sibilants. We trained `nvs-p-v5` from the same public pruned Mel-Band RoFormer with the same structure, size and cost. Five things changed: labels from two teachers, dry studio vocals with exact answers, a pair of penalties for lost partials and for extra energy, a loss on the worst 5 % of level errors, and a last stage on real songs that trains only the output heads below 2 kHz.

On the 50 test songs of MUSDB18-HQ, missing accompaniment fell from 3.67 to 2.57 dB, and did so in every song (median change −1.06 dB, 95 % interval −1.19 to −0.93). Treble loss during sibilants fell from 6.26 to 2.42 dB. Mean vocal SDR rose by only 0.10 dB, to 10.90 dB. The cost is more added energy, +0.15 dB on the same songs. In a blind test, one listener preferred a predecessor trained with the same recipe in 10 of 12 songs and never preferred `nvs-p-v4`.

## 1. The problem

The network estimates the vocals $\hat v$ of a mix $x = v + a$. The accompaniment is the rest:

$$\hat a = x - \hat v = a + (v - \hat v) .$$

Every error in the vocals appears in the accompaniment with the opposite sign and at the same absolute size. It is masked much less there, because the accompaniment is often far softer than the voice. Two kinds of error sound different:

- **Extra energy.** Voice that was not removed. The listener hears a faint singer or a hiss on consonants.
- **Missing energy.** Instrument that was taken for voice. Held notes get weaker with every syllable and recover in between, much like a compressor driven by the voice. We call the rapid part of it *flutter*.

SDR adds both into one number per song, dominated by loud passages. It cannot say which kind of error is there, or whether it is concentrated on a few notes. A piano partial 20 dB below the voice contributes 1 % of the power; losing it completely barely moves the score, yet it is plainly heard. Section 5 therefore measures the two kinds of error separately.

## 2. Model and deployment

`nvs-p-v5` is a Mel-Band RoFormer [1]: the spectrum is split into 60 mel-spaced bands, attention runs along time and along bands in turn, and one small network per band turns the result into a complex mask. We start from a public version that was pruned and distilled from a larger model [2]. We did not change its structure.

| | |
|---|---|
| Parameters | 105 M |
| Cost | 50.7 GMAC per second of audio, stereo |
| Transform | 2048 points, hop 441 (10 ms), 44.1 kHz stereo |
| Window | 768 frames (7.7 s), neighbours overlap by 6 % with a cross-fade |
| CPU file | 109 MB, 8-bit linear layers, ExecuTorch with XNNPACK |
| NPU file | 210 MB, 16-bit floats, Hexagon backend of ggml |

The structure being fixed, `nvs-p-v5` runs exactly as fast as `nvs-p-v4` on the same runtime. Everything below is about the weights, except Section 5.8.

## 3. Data

![Training data](figures/data.png)

**Figure 1.** (a) Training audio by source and licence. (b) Distribution of the vocal level per second. About half of all FMA seconds have no vocals at all; dry vocals are almost always active.

| Source | Used for training | Answer | Licence |
|---|---|---|---|
| FMA [3] | 8,014 tracks, 481 h | Estimated by teachers | CC0, public domain, CC BY |
| GTSinger [4], M4Singer [5] | 1,706 recordings, 64 h | Exact: dry vocals mixed with an accompaniment without vocals | CC BY-NC-SA 4.0 |
| MUSDB18-HQ [6], training part | 86 songs, 5.3 h | Exact: true stems | Non-commercial |

**Two teachers.** FMA tracks have no stems, so larger models provide the answers. Duality [7] rarely takes an instrument for a voice, but is less accurate. BS-RoFormer 1297 [8] scores 0.55 dB more, but on the validation songs it removes instruments in 3.4 % of the seconds without vocals (Duality: 1.6 %). We use the mean of both below 4 kHz, only the second one above 7 kHz, and silence wherever either of them hears nobody.

**Licences.** GTSinger and M4Singer are ShareAlike, and so are 2,742 of the FMA training tracks, under a different ShareAlike licence. Both cannot be satisfied by the same weights, so these FMA tracks are dropped whenever a list is read. This rule concerns FMA only; it does not settle the open questions about the second teacher, whose file has no licence statement and whose training data is not documented.

**Exact answers matter most.** A teacher makes the same kind of mistake the student should unlearn. The penalties of Section 4.2 are therefore computed only where the true accompaniment is known.

## 4. Training

### 4.1 Stages

![Stages](figures/lineage.png)

**Figure 2.** How the weights were made. Every arrow passes on weights. `mean70` to `no23c` are also points where changes are scaled down or left out without any training.

Weight arithmetic does much of the work here. If $\theta_0$ are the weights before a stage and $\theta_1$ those after it, we often keep $\theta_0 + c\,(\theta_1 - \theta_0)$ with $c < 1$. A short fine-tuning moves the weights in a direction that is useful on average and in others that only fit the sample; scaling back removes more of the second kind. Three examples:

- `mean70` keeps 70 % of the mean change of three runs that differ in their data.
- `d80c` keeps 80 % of the change of `e45c_dip`. In the first version of this stage (before the ShareAlike tracks were removed) that raised validation SDR by 0.075 dB and kept 87 % of the gain in level errors. The factor was chosen on the same 14 validation songs.
- `no23c` leaves out the change of layers 2 and 3. Adding the change of one group of layers at a time showed that these two only brought back sung phrases ([E52](experiments.md)).

### 4.2 Losses

All signals are first brought to the same loudness per window. $A$ and $\hat A$ are the complex spectra of the true and the estimated accompaniment.

**Main loss.** L1 on the waveform plus ten times the L1 between complex spectra at five resolutions (4096 to 256 points).

**Holes.** For bins within 30 dB of the loudest one in the frame, the share of the true partial that is gone, measured in the direction of the true phase:

$$\ell = \frac{\mathrm{Re}\big((A - \hat A)\,\overline{A}\big)}{|A|^2}, \qquad L_\text{hole} = \operatorname{mean}\ \min\big(\max(\ell - 0.15,\,0),\ 1.5\big).$$

It is relative to the partial itself, so a soft piano note counts as much as a loud one. It looks at one phase direction, so filling the hole with leftover voice earns nothing on average.

*Example.* A partial has $|A| = 1$, and the model removes 40 % of it. Then $\ell = 0.4$ and the loss is 0.25. If the model instead leaves in some voice at a right angle to $A$ so that $|\hat A| = 1$ again, the level looks perfect, but $\ell$ is still 0.4.

**Spill.** With $L_\text{hole}$ alone the model learns to remove less of everything. The counterpart punishes the accompaniment for being more than 3 dB too loud, down to 50 dB below the loudest bin of the frame:

$$L_\text{spill} \propto \sum \max\Big(10\log_{10}\frac{|\hat A|^2 + f}{|A|^2 + f} - 3,\ 0\Big),$$

where the floor $f$ keeps inaudible bins out.

**Worst level errors.** We compared several measures with ratings of 30 excerpts. The one that agreed best was the level error of the worst 5 % of cells, a cell being a third of an octave by 23 ms. So we train on it directly:

$$L_\text{dip} = \operatorname{mean}_{\text{worst }5\,\%}\ \Big|10\log_{10}\frac{\hat E + f}{E + f}\Big| .$$

**Others.** A compressed-magnitude loss for quiet places, a penalty in dB for output where nobody sings, a pre-emphasized copy of the main loss for sibilants and, in one stage, a discriminator with four window lengths that looks at the accompaniment. The formulas are in [`nvs/losses.py`](../nvs/losses.py) and [`nvs/adv.py`](../nvs/adv.py).

**Balance.** The gradients of these losses differ by orders of magnitude. In our first attempt the penalties together had 17 times the gradient of the main loss, and total error was hardly trained at all. In the later stages every extra loss is therefore rescaled per window to a fixed share of the gradient of the main loss:

```
est  = model(mix)                          # one window
g    = gradient of main loss at est
push = g
for each extra loss L with share w:        # 0.5 pre-emphasis, 0.5 penalties, 1.0 worst level errors
    h    = gradient of L at est
    push = push + h * (w * |g| / |h|)
backpropagate push through the model
```

A share of 1.0 means that this loss pushes the output as hard as the main loss, whatever its own unit is.

### 4.3 Real songs in the last stage

Mixes made from separate recordings lack what makes real songs hard: shared reverb, mastering, doubled vocals. In `e60c`, 40 % of the windows are real FMA songs. The second teacher answers them during training, but only where it can be trusted. With $T$ and $D$ the vocals of the two teachers and $C$ those of the model at the start of the stage, the trust in a cell is

$$w = \max\Big(0,\ 1 - 10\,\frac{\sum|T - D|^2}{\sum|T|^2 + \sum|D|^2}\Big) \quad\text{for 100 Hz to 2 kHz, else } 0,$$

summed over 3 bins × 5 frames, and the answer is $w\,T + (1-w)\,C$. Where the teachers disagree, the answer is "do not change". On average the trust between 100 Hz and 2 kHz was 0.35. Only the 24 output heads that end below 2 kHz are trained, so nothing above can get worse.

### 4.4 Course of the training

![Training curves](figures/training.png)

**Figure 3.** (a to c) Validation during the first four runs: (a) vocal SDR on windows from the 14 validation songs, (b) missing accompaniment on the same windows, (c) share of 618 seconds without vocals in which an instrument is removed. `e38_adv` gives up SDR for a fuller accompaniment; its change is halved in `mhh`. (d) Worst level errors on the training windows of the later stages. The level of `e60c` is not comparable, because its windows include real songs.

All runs together took 5.5 hours on one RTX 5070 Ti.

## 5. Results

### 5.1 How we measure

- **Test:** the 50 test songs of MUSDB18-HQ. Whole songs, 8-bit weights as on the phone CPU. Never used for training or selection.
- **Clips:** 61 excerpts of 12 s from 24 accompaniments. 14 come from MUSDB18-HQ validation songs that also served to choose checkpoints, 10 from FMA tracks that no model has seen.
- **Validation:** the 14 validation songs, for comparing stages.

**The song is the unit.** Seconds, cells and clips of one song are not independent, so each measure is first reduced to one number per song. We report the median of the paired differences between models with a percentile bootstrap interval over songs (20,000 draws), and a two-sided Wilcoxon signed-rank test. Tests shown in one figure are Holm-corrected. The code is [`repro/stats.py`](../repro/stats.py).

**Missing and added energy.** The spectrum in 512 mel bands, frames in which someone sings, cells that are audible. The mean depth in dB of the cells where the accompaniment is too weak is the missing energy; where it is too strong, the added energy.

### 5.2 Test songs

| Mean over 50 songs | `nvs-p-v4` | `nvs-p-v5` | Median change per song [95 % interval] | Better in | *p* |
|---|---|---|---|---|---|
| Missing accompaniment (dB, lower is better) | 3.671 | 2.565 | −1.06 [−1.19, −0.93] | 50 | 1.8 × 10⁻¹⁵ |
| Treble loss during sibilants (dB, lower is better) | 6.261 | 2.415 | −3.72 [−4.36, −3.31] | 49, 1 equal | 1.1 × 10⁻⁹ |
| Vocal SDR, whole song (dB) | 10.802 | 10.903 | +0.064 [0.029, 0.099] | 38 | 2.5 × 10⁻⁶ |
| Vocal cSDR, median of songs (dB) | 10.637 | 10.770 | +0.049 [0.019, 0.102] | 36, 2 equal | 0.0004 |
| Local error, worst 5 % (dB, lower is better) | −9.625 | −9.784 | −0.066 [−0.144, −0.000] | 32 | 0.0007 |
| **Added energy (dB, lower is better)** | 1.655 | 1.803 | **+0.154 [0.135, 0.181]** | **3** | 6.6 × 10⁻¹² |
| **Treble added during sibilants (dB, lower is better)** | 0.640 | 0.702 | **+0.041 [0.026, 0.050]** | **8** | 5 × 10⁻⁷ |
| Seconds without vocals in which instruments are removed | 1.11 % | 0.98 % | 34 and 30 of 3,067 s | | |
| Same, clearly audible | 0.49 % | 0.52 % | | | |

![Test songs](figures/test_songs.png)

**Figure 4.** `nvs-p-v5` minus `nvs-p-v4` for each of the 50 test songs, sorted. Blue dots are improvements, red crosses are losses. Line and band: median and its 95 % bootstrap interval. *p*: Wilcoxon signed-rank, Holm-corrected over the four panels.

The change is one-sided. Every song loses less accompaniment, and almost every song gains a little extra energy. The loss that disappears is about seven times as large as the energy that is added, on the same dB scale. SDR improves reliably but only slightly, which is why it would not have predicted how clear the difference sounds.

### 5.3 Sustained notes under the voice

This measure was built for the complaint itself. In the *true* accompaniment we look for held notes: a cell is one frequency bin over 200 ms, between 108 and 1787 Hz, that stands out as a spectral peak (≥ 6 dB) and whose level is steady (standard deviation ≤ 2 dB). The choice never depends on a model. A cell counts as overlapped when the voice in it is louder than −10 dB relative to the accompaniment, and as weakened when the output is at least 3 dB too soft, i.e. has lost half its power. *Flutter* is the standard deviation of the gain over the 20 frames of the cell; the true accompaniment scores 0.

![Sustained notes](figures/sustained_notes.png)

**Figure 5.** Clips, one row per accompaniment (23 of 24; one has only 5 cells and is not drawn). Ticks above the axis: medians over all 24. (a) Held notes overlapped by the voice. (b) Control: held notes in cells with almost no voice. (c) Flutter of the notes in (a), 90th percentile per song. The teacher is BS-RoFormer 1297.

| Median over 24 accompaniments | `nvs-p-v4` | `nvs-p-v5` | Teacher | Median change per song [95 % interval] | Better / equal / worse | *p* |
|---|---|---|---|---|---|---|
| Weakened, overlapped (%) | 18.4 | 12.5 | 9.0 | −5.72 [−6.69, −4.46] | 23 / 1 / 0 | 2.7 × 10⁻⁵ |
| Flutter, overlapped (dB) | 3.75 | 3.12 | 2.17 | −0.29 [−0.49, −0.19] | 24 / 0 / 0 | 1.2 × 10⁻⁷ |
| Weakened, no voice (%) | 0.0 | 0.0 | 0.0 | 0 | 0 / 24 / 0 | |

The control row shows that the damage is tied to the voice. On the 10 accompaniments that were never used for selection, the first two rows improve by 5.3 points and 0.40 dB, in all 10. `nvs-p-v5` closes about three fifths of the gap to the teacher in the first row and about two fifths in the second one.

*The same measure on the 50 whole test songs is still being computed and will be added here.*

### 5.4 Dependence on the level of the voice

![Voice level](figures/ratio_response.png)

**Figure 6.** Clips. (a) Share of weakened held notes and (b) mean flutter against the voice-to-accompaniment ratio inside the cell. Means over songs with 95 % bootstrap intervals. (c) Distribution of the level error in overlapped cells.

As long as the voice is at least 15 dB softer than the instrument, fewer than 1 % of the notes are weakened. Then damage grows with the voice in all three models:

| Voice relative to the accompaniment in the cell | `nvs-p-v4` | `nvs-p-v5` | Teacher |
|---|---|---|---|
| −10 to −5 dB | 2.9 % | 2.3 % | 0.9 % |
| 0 to 5 dB | 15.9 % | 10.4 % | 3.0 % |
| 10 to 15 dB | 43.1 % | 30.9 % | 21.5 % |
| 20 to 25 dB | 56.3 % | 45.0 % | 29.7 % |

Panel (c) shows an asymmetry that averages hide. Of the 5,083 overlapped cells, 39.6 % are at least 1 dB too soft in `nvs-p-v4`, and only 3.1 % at least 1 dB too loud. In `nvs-p-v5` it is 31.4 % and 4.7 %. Even the teacher errs mostly on the soft side (22.2 % and 4.1 %).

### 5.5 Where in the spectrum

![Bands](figures/bands.png)

**Figure 7.** Clips, third-octave bands, medians over songs with 95 % bootstrap intervals. (a) Accompaniment energy missing where the voice overlaps it. (b) Excess energy where the voice is at least 10 dB louder than the accompaniment.

Panel (b) is the price. Relative to `nvs-p-v4`, excess energy in voice-dominated bins grows by 1.2 dB [0.8, 1.4] between 100 and 2000 Hz, 3.1 dB [2.4, 4.1] between 2 and 4 kHz, and 3.7 dB [2.3, 4.4] between 4 and 10 kHz. It stays 26 to 27 dB below the voice. Excess energy is a stand-in for leftover voice: it cannot tell voice from any other added sound.

![Spectrograms](figures/spectrogram.png)

**Figure 8.** Two passages picked by a fixed rule among songs with at least 50 overlapped cells: left, the song whose improvement is closest to the median; right, the one with the largest improvement. (a, b) True accompaniment. (c to h) Output minus truth, blue too weak, red too strong. The percentages cover all clips of the song, not only the 5 s shown.

### 5.6 What each stage contributes

*The measurements after every training stage are still being computed and will be added here.*

### 5.7 Blind listening

![Blind test](figures/listening.png)

**Figure 9.** (a) Votes on 12 songs. (b) The same votes against the difference in vocal SDR of each excerpt.

One listener compared `e60` with `nvs-p-v4` on 12 songs, one 12 s excerpt each, next to the original accompaniment. Loudness was matched to within 0.02 LU and the order was random and balanced. Rules for the decision were written down beforehand. `e60` won 10, two were ties, `nvs-p-v4` won none: 100 % of the decided votes, exact 95 % interval 69 to 100 %, two-sided binomial *p* = 0.002. Three excerpts were repeated with sides swapped; two votes were the same, one became a tie. All three remarks about dull or fluttering instruments were about `nvs-p-v4`.

What this does **not** show:

- `e60` is not the released model. It used FMA tracks under CC BY-SA; the stages after `mhh` were then trained again without them. In the listening measures of the clips the two differ by at most 0.03 dB, but nobody has compared them blind.
- One listener, who also directs this project, and 12 songs of this listener's choice. The versions were hidden, but the wish for a better model was not. The result says little about other people or genres.
- The excerpts were rendered on a PC, not by the phone runtime.

Panel (b) is worth a look: in three of the ten wins, SDR had not improved at all.

### 5.8 On the phone

![Phone](figures/phone.png)

**Figure 10.** (a) Speed and (b) energy over idle of the whole phone, screen off, unplugged. Bars are medians, dots single runs. Measured with the weights of earlier Ultra models, which have the same graph.

![Runtime](figures/runtime.png)

**Figure 11.** OnePlus 15. (a) NPU time by operator before and after the new attention kernel (`nvs-p-v2` weights). (b) Network time in three alternating rounds (`e60` weights). (c) Distance between the output on the phone and the 32-bit PyTorch output for one window each of three public clips (`nvs-p-v5`).

Band attention consists of 384 small problems per call, each with 52 queries and 52 keys. The stock kernels spend most of their time moving data for them. The new kernel gives each thread one whole problem, loads it into on-chip memory once, and prefetches the next. Band attention drops from 108 to 55 ms, a window from 524 to 456 ms (13 %). The error from 8-bit numbers on the CPU is 38 to 40 dB below the signal, that of the 16-bit NPU path 64 to 65 dB. The accompaniment error of the model itself is around 17 dB below, so neither limits quality.

On phones with SME but without SME2, a rewritten packing step gives byte-identical results with 7.3 % fewer cycles on one thread. With four threads we measured no reliable difference.

## 6. Why it sounds better

Three observations fit together:

1. **The damage that was reduced is the damage that was heard.** All three remarks of the listener were about dull or fluttering instruments, all on the old model. Those are the two measures of Section 5.3: weakened notes improve in 23 of 24 accompaniments and are unchanged in one, flutter improves in all 24.
2. **It was reduced everywhere.** 50 of 50 songs lose less accompaniment. A listener who hears any song hears the change.
3. **The price is well hidden.** The extra energy sits where the voice was loudest, 26 to 27 dB below it. In a karaoke mode the user's own singing falls in the same places.

This is an explanation that agrees with the data, not a proof. The test compares two complete models. It cannot separate the contribution of each measure, and all of them moved together. Leftover voice can also fill part of a hole, so not all of the gain in level has to be better preserved instruments.

## 7. Limits

- More energy is left where the voice dominates, most of all above 2 kHz (Figure 7b). Listeners who care more about a trace of voice than about full instruments may prefer `nvs-p-v4`.
- Flutter is reduced, not gone. On the clips the teacher, with about ten times the computation, reaches 2.2 dB where we reach 3.1 dB.
- A chopped, sampled voice can be taken for a synthesizer and stay in completely.
- Several further attempts to reduce flutter at the same cost failed ([E61 to E67, E73](experiments.md)). We do not know whether that is a limit of the size of the model or of our training.
- The hard examples `ok.json` were checked by an audio language model on one 12 s excerpt per song, not by people.
- The training was adjusted on 14 validation songs over many experiments. Results on them are optimistic; the 50 test songs are the fair comparison.
- Heat and speed over a long session on a phone have not been measured.

## 8. Reproducing this

[training.md](training.md) lists every download with its checksum, the data steps, and one command that runs all stages. [`repro/`](../repro) holds the track lists, the logs behind Figure 3 and the results behind every table. Every figure except Figure 8 can be redrawn from it without a GPU and without audio; Figure 8 needs the audio of the two clips.

## References

1. J.-C. Wang, W.-T. Lu, M. Won. Mel-Band RoFormer for Music Source Separation. arXiv:2310.01809, 2023.
2. V. Popelenkov. mel-band-roformer-duality-student. Hugging Face, `musetric/mel-band-roformer-duality-student`, Apache-2.0.
3. M. Defferrard, K. Benzi, P. Vandergheynst, X. Bresson. FMA: A Dataset for Music Analysis. ISMIR 2017.
4. Y. Zhang et al. GTSinger: A Global Multi-Technique Singing Corpus with Realistic Music Scores for All Singing Tasks. NeurIPS 2024 Datasets and Benchmarks.
5. L. Zhang et al. M4Singer: A Multi-Style, Multi-Singer and Musical Score Provided Mandarin Singing Corpus. NeurIPS 2022 Datasets and Benchmarks.
6. Z. Rafii, A. Liutkus, F.-R. Stöter, S. I. Mimilakis, R. Bittner. MUSDB18-HQ, an uncompressed version of MUSDB18. Zenodo, doi:10.5281/zenodo.3338373, 2019.
7. Aname-Tommy. Mel-Band-Roformer_Duality. Hugging Face, Apache-2.0.
8. BS-RoFormer Viperx 1297, distributed with Ultimate Vocal Remover. Architecture: W.-T. Lu, J.-C. Wang, Q. Kong, Y.-N. Hung. Music Source Separation with Band-Split RoPE Transformer. arXiv:2309.02612, 2023.
