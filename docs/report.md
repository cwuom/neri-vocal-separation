# Less damage to the accompaniment with the same network: the `nvs-p-v5` vocal separation model

Technical report, version 1.0, 22 December 2026. Code, track lists, logs and raw results are in this repository; the weights are in the release [vocal-separation-v4](https://github.com/cwuom/NeriPlayer/releases/tag/vocal-separation-v4).

## Abstract

A karaoke mode plays the song minus its vocals. What the listener hears is therefore the error of the separator, laid bare in the accompaniment. Our previous on-device model, `nvs-p-v4`, had two audible faults: held piano, guitar and string notes became weaker and fluttered while someone sang, and the treble of the accompaniment went dull on sibilants. We trained `nvs-p-v5` from the same public pruned Mel-Band RoFormer with the same structure, size and amount of computation. Five things changed: labels from two teachers, dry studio vocals with exact answers, a pair of penalties for lost partials and for extra energy, a loss on the worst 5 % of level errors, and a last stage on real songs that trains only the output heads below 2 kHz.

We tested on the 50 test songs of MUSDB18-HQ. Where the accompaniment is too soft, it is now 2.57 dB too soft on average instead of 3.67 dB, and this improved in every song (median change −1.06 dB, 95 % interval −1.19 to −0.93). In a fixed set of time-frequency cells that hold a steady note under the voice, the share that is weakened by 3 dB or more fell from 15.1 to 9.0 % (median song; better in 45 of 47). Where the voice dominates the treble, as in sibilants, treble loss fell from 6.26 to 2.42 dB. Mean vocal SDR rose by only 0.10 dB, to 10.90 dB. The cost is more energy left where the voice dominates: 1.5 dB more between 100 Hz and 2 kHz, 2.7 dB more from 2 to 4 kHz and 3.3 dB more from 4 to 10 kHz (medians), which puts it 19 to 22 dB below the voice.

In a blind test, one listener, who also directs this project, preferred `e60` to `nvs-p-v4` in 10 of 12 self-chosen songs, with two ties. `e60` is an earlier model made with the same recipe; its training still included tracks under a ShareAlike licence that were removed for `nvs-p-v5`. The released model itself has not been in a blind test.

## 1. The problem

The network estimates the vocals $`\hat v`$ of a mix $`x = v + a`$. The accompaniment is the rest:

```math
\hat a = x - \hat v = a + (v - \hat v) .
```

Every error in the vocals appears in the accompaniment with the opposite sign and at the same absolute size. There, the loud voice that could mask it is gone. We look at two kinds of error:

- **Extra energy:** the output is louder than the true accompaniment. This happens when voice is not removed: a faint singer, or a hiss on consonants.
- **Missing energy:** the output is softer. This happens when instruments are removed together with the voice. Held notes get weaker with every syllable and recover in between, much like a compressor driven by the voice. We call the rapid part of it *flutter*.

Both are stand-ins. With $`R = \hat A - A`$ the error of the accompaniment in one spectral bin, the change in energy there is $`|\hat A|^2 - |A|^2 = 2\,\mathrm{Re}(R\overline{A}) + |R|^2`$. Leftover voice in opposite phase therefore lowers the level (as long as $`|R| < 2|A|`$), and leftover voice in phase can hide a loss. A level alone does not say what caused it.

SDR compares the total squared error of the waveform with the energy of the voice, in one number per song. It cannot say which kind of error is there, or whether it is concentrated on a few notes. A piano partial 20 dB below the voice has 1 % of its power. At a vocal SDR of 11 dB the error already has 8 %, so losing that partial completely for as long as the voice sounds would cost about 0.5 dB, and losing it now and then far less. Section 5 therefore measures the two kinds of error separately.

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

From band 44 upwards, neighbouring bands are merged in pairs before the attention layers, so attention along the bands sees 52 positions.

`nvs-p-v5` executes the same operations as `nvs-p-v4`, so we expect the same speed and energy; the two releases were not timed against each other. Everything below is about the weights, except Section 5.8.

## 3. Data

![Training data](figures/data.png)

**Figure 1.** (a) Training audio by source and licence. (b) Distribution of the vocal level per second, for FMA according to the first teacher. In about half of all FMA seconds it hears no vocals; dry vocals are almost always active.

| Source | Used for training | Answer | Licence |
|---|---|---|---|
| FMA [3], after removing ShareAlike tracks | 8,014 tracks, 481 h | Estimated by teachers | CC0, public domain, CC BY |
| GTSinger [4], M4Singer [5] | 1,706 recordings, 64 h | Exact: dry vocals mixed with an accompaniment without vocals | CC BY-NC-SA 4.0 |
| MUSDB18-HQ [6], training part | 86 songs, 5.3 h | Exact: true stems | Non-commercial |

**Two teachers.** FMA tracks have no stems, so larger models provide the answers. Duality [7] rarely takes an instrument for a voice, but is less accurate. On the 14 validation songs, the mean vocal SDR of BS-RoFormer 1297 [8] is 0.55 dB higher, but it removes instruments in 3.4 % of the seconds without vocals (Duality: 1.6 %). We average their complex spectra below 4 kHz, use only the second one above 7 kHz, and move linearly from one rule to the other in between. The result is then faded to silence in every quarter second in which either teacher is more than 50 dB below the mix (full level from −35 dB; one slot of margin on both sides). The code is [`nvs/fuse.py`](../nvs/fuse.py).

**Licences.** GTSinger and M4Singer are ShareAlike. The training part of our FMA list first held another 2,742 tracks under a different ShareAlike licence. We did not want to rely on one set of weights satisfying two such licences, so these tracks are now dropped whenever a list is read, which leaves the 8,014 of the table. The earlier model `e60` of the listening test still used them. This is a precaution, not legal advice. It concerns FMA only; it does not settle the open questions about the second teacher, whose file has no licence statement and whose training data is not documented.

**Where exact answers are used.** A teacher makes the same kind of mistake the student should unlearn. The penalties of Section 4.2 are therefore computed only where the true accompaniment is known. We did not run an experiment that isolates the effect of this choice.

## 4. Training

### 4.1 Stages

![Stages](figures/lineage.png)

**Figure 2.** How the weights were made. Every arrow passes on weights. `mean70` to `no23c` are also points where changes are scaled down or left out without any training.

Weight arithmetic does much of the work here. If $`\theta_0`$ are the weights before a stage and $`\theta_1`$ those after it, we often keep $`\theta_0 + c\,(\theta_1 - \theta_0)`$ with $`0 \le c < 1`$. This shrinks the whole change evenly; it does not pick out the good part of it. In our runs a smaller step often gave back SDR while keeping most of the gain in level errors. We chose the factors by measuring, and cannot say which part of a change was responsible. Three examples:

- `mean70` keeps 70 % of the mean change of three runs that differ in their data.
- `d80c` keeps 80 % of everything that changed between `mean70` and `e45c_dip`. In the first version of this stage (before the ShareAlike tracks were removed) that raised validation SDR by 0.075 dB and kept 87 % of the gain in level errors. The factor was chosen on the same 14 validation songs.
- `no23c` puts layers 2 and 3 back to their state in `mean70`. When the change of one group of layers was added at a time, these two brought sung phrases back without a gain in our other measures ([E52](experiments.md)). In the final run the effect was small (Section 5.6).

### 4.2 Losses

All signals are first brought to the same loudness per window. $`A`$ and $`\hat A`$ are the complex spectra of the true and the estimated accompaniment.

**Main loss.** L1 on the waveform plus ten times the L1 between complex spectra at five resolutions (4096 to 256 points).

**Holes.** For bins within 30 dB of the loudest one in the frame, the share of the true partial that is gone, measured in the direction of the true phase:

```math
\ell = \frac{\mathrm{Re}\big((A - \hat A)\,\overline{A}\big)}{|A|^2}, \qquad L_\text{hole} = \mathrm{mean}\ \min\big(\max(\ell - 0.15,\,0),\ 1.5\big).
```

It is relative to the partial itself, so a soft piano note counts as much as a loud one. It looks at one phase direction. Leftover voice at a right angle to the instrument does not change $`\ell`$. Leftover voice that happens to be in phase lowers it, and can lower the loss. So $`\ell`$ is not strictly the share of the instrument that was removed.

*Example.* A partial has $`|A| = 1`$, and the model removes 40 % of it. Then $`\ell = 0.4`$ and the loss is 0.25. If the model instead leaves in some voice at a right angle to $`A`$ so that $`|\hat A| = 1`$ again, the level looks perfect, but $`\ell`$ is still 0.4.

**Spill.** With $`L_\text{hole}`$ alone the model learns to remove less of everything. The counterpart punishes an accompaniment that is too loud:

```math
L_\text{spill} \propto \sum \max\Big(10\log_{10}\frac{|\hat A|^2 + f}{|A|^2 + f} - 3,\ 0\Big),
```

where $`f`$ is the power 50 dB below the loudest bin of the frame. Being added to both powers, it makes very soft bins count less. There is no hard limit below which a bin is ignored.

**Worst level errors.** Which error should be trained away? We compared six measures with scores for 33 short excerpts, each in five or six versions. The scores came from an audio language model (gpt-6.3-astra) that did not know which version it heard, not from people. The level error of the worst 5 % of cells, a cell being a third of an octave by 23 ms, agreed best. For each excerpt we subtracted the mean over its versions from scores and measures, then computed the Spearman correlation over all excerpts together: −0.74 [−0.79, −0.68], against −0.30 [−0.45, −0.13] for the total error (95 % intervals from redrawing excerpts). Two caveats apply. Two of the versions had already been trained on this measure, and it was not checked on a separate set of excerpts. We train on it directly:

```math
L_\text{dip} = \mathrm{mean}_{\text{worst }5\,\%}\ \Big|10\log_{10}\frac{\hat E + f}{E + f}\Big| ,
```

with $`E`$ and $`\hat E`$ the energy in a cell and $`f`$ the power 60 dB below the loudest moment of the window.

**Others.** A compressed-magnitude loss for quiet places, a penalty in dB for output where nobody sings, a pre-emphasized copy of the main loss for sibilants and, in one stage, a discriminator with four window lengths that looks at the accompaniment. The formulas are in [`nvs/losses.py`](../nvs/losses.py) and [`nvs/adv.py`](../nvs/adv.py).

**Balance.** The gradients of these losses differ by orders of magnitude. In our first attempt the penalties together had 17 times the gradient of the main loss, and total error was hardly trained at all. In the later stages every extra loss is therefore rescaled per window to a fixed share of the gradient of the main loss:

```
est  = model(mix)                          # one window
g    = gradient of main loss at est
push = g
for each extra loss L with share w:        # 0.5 pre-emphasis, 0.5 penalties, 1.0 worst level errors
    h    = gradient of L at est
    push = push + h * (w * |g| / max(|h|, 1e-12))
backpropagate push through the model
```

$`|\cdot|`$ is the Euclidean norm over all samples of one window. The scale is a constant for the backward pass, and a loss without a gradient adds nothing. The two penalties and the quiet-place loss share one gradient and one share of 0.5. A share of 1.0 means that this loss pushes the *output* as hard as the main loss. How much of that push reaches the weights is another matter: in a later experiment 20 % at the output became about 9 % at the masks ([E73](experiments.md)).

### 4.3 Real songs in the last stage

Mixes made from separate recordings lack what makes real songs hard: shared reverb, mastering, doubled vocals. In `e60c`, 40 % of the windows are real FMA songs. The second teacher answers them during training, but only where it can be trusted. With $`T`$ and $`D`$ the vocals of the two teachers and $`C`$ those of the model at the start of the stage, the trust in a cell is

```math
w = \max\Big(0,\ 1 - 10\,\frac{\sum|T - D|^2}{\sum|T|^2 + \sum|D|^2}\Big) \quad\text{for 100 Hz to 2 kHz, else } 0,
```

summed over 3 bins × 5 frames, and the answer is $`w\,T + (1-w)\,C`$. The more the teachers disagree, the closer the answer is to $`C`$. At $`w = 0`$ it is $`C`$ itself, which tells the model to stay as it is; other cells and losses can still move it. Where both teachers are silent, a small constant in the denominator makes $`w = 1`$, so the answer is silence. On average the trust between 100 Hz and 2 kHz was 0.35. Only the 24 output heads whose bands end below 2 kHz are trained. The masks above are thus left as they were in this last stage; the earlier stages did change them.

### 4.4 Course of the training

![Training curves](figures/training.png)

**Figure 3.** (a to c) Validation during the first four runs: (a) vocal SDR on windows from the 14 validation songs, (b) missing accompaniment on the same windows, (c) share of 618 seconds without vocals in which an instrument is removed. `e38_adv` gives up SDR for a fuller accompaniment; its change is halved in `mhh`. (d) Worst level errors on the training windows of the later stages. The level of `e60c` is not comparable, because its windows include real songs.

All runs together took 5.5 hours on one RTX 5070 Ti.

## 5. Results

### 5.1 How we measure

- **Test:** the 50 test songs of MUSDB18-HQ, whole songs. We never used them for training or selection. The table in 5.2 uses 8-bit weights as on the phone CPU, 5.3 the full-precision ones. We cannot rule out that the second teacher, whose training data is unknown, has seen them.
- **Clips:** 61 excerpts of 12 s from 24 accompaniments. 28 excerpts come from the 14 MUSDB18-HQ validation songs. The other 33 are our own mixes: dry vocals of two singers held out from training over 10 held-out FMA tracks in which the first teacher hears no voice, with the vocals −6 to 15 dB relative to the backing ([`soft_set.py`](../scripts/data/soft_set.py)). These clips were used throughout development to compare candidates, so results on them describe; they do not confirm.
- **Validation:** the 14 validation songs, for comparing stages.

**The song is the unit.** Seconds, cells and clips of one song are not independent, so for the comparisons in Sections 5.2 and 5.3 each measure is first reduced to one number per song. For every song we take the difference between the two models and report the median of these differences. Where we pool seconds or cells instead, we say so. Its 95 % interval comes from redrawing the songs 20,000 times (percentile bootstrap); it covers the choice of songs, not the randomness of training or of our choices during development. *p* is a separate, exact two-sided Wilcoxon signed-rank test; songs without a difference are left out. It ranks the differences by size and tests whether they are symmetric about zero, so it can disagree with a count of better and worse songs. The *p* values in the tables are not corrected for multiple tests; those in Figure 4 are, over its four panels (Holm). The code is [`repro/stats.py`](../repro/stats.py).

The measures in the table of Section 5.2 are:

| Measure | Definition |
|---|---|
| Missing, added energy | Spectrum of 4096 points, hop 1024, in 512 mel bands, in dB. Frames in which the voice sounds; cells in which the true or the estimated accompaniment is above a fixed low threshold. *Missing* is the mean depth of the cells that are too soft, *added* the mean height of those that are too loud |
| Treble loss, treble added | Energy between 6 and 16 kHz per frame, only in frames where the voice is louder there than the accompaniment and within 30 dB of its own maximum. Mean of the negative and of the positive part of the level error. These frames are mostly expected to be sibilants, but any other treble of the voice counts as well |
| Local error | Error energy relative to the accompaniment in every quarter second with vocals; the 95th percentile, i.e. the edge of the worst 5 %. Negative when the error is softer than the accompaniment. Not the same as $`L_\text{dip}`$ |
| SDR, cSDR | $`10\log_{10}(\sum v^2 / \sum(v - \hat v)^2)`$ over the whole song and both channels; the median of the same over 1 s pieces |
| Instruments removed | Whole seconds in which the true voice is 60 dB or more below the accompaniment, and the share of them in which the model's vocals are within 20 dB of it ("louder": within 10 dB). The thresholds are numbers, not results of a listening test |

*Missing* and *added* are averages over the cells that err in that direction, and these cells differ between models. They say how deep the errors are, not how many there are. Section 5.3 uses cells that are fixed in advance and also counts them. The exact code is [`scripts/eval/songs.py`](../scripts/eval/songs.py) with [`nvs/evaluation.py`](../nvs/evaluation.py).

### 5.2 Test songs

| | `nvs-p-v4` | `nvs-p-v5` | Median change per song [95 % interval] | Better in | *p* |
|---|---|---|---|---|---|
| Missing energy (dB, lower is better) | 3.671 | 2.565 | −1.06 [−1.19, −0.93] | 50 | 1.8 × 10⁻¹⁵ |
| Treble loss under vocal treble (dB, lower is better) | 6.261 | 2.415 | −3.72 [−4.36, −3.31] | 49, 1 equal | 3.6 × 10⁻¹⁵ |
| Vocal SDR, whole song (dB) | 10.802 | 10.903 | +0.064 [0.029, 0.099] | 38 | 2.5 × 10⁻⁶ |
| Vocal cSDR, median of songs (dB) | 10.637 | 10.770 | +0.049 [0.019, 0.102] | 36, 2 equal | 0.0003 |
| Local error, worst 5 % (dB, lower is better) | −9.625 | −9.784 | −0.066 [−0.144, −0.00002] | 32 | 0.0007 |
| **Added energy (dB, lower is better)** | 1.655 | 1.803 | **+0.154 [0.135, 0.181]** | **3** | 6.6 × 10⁻¹² |
| **Treble added under vocal treble (dB, lower is better)** | 0.640 | 0.702 | **+0.041 [0.026, 0.050]** | **8** | 5 × 10⁻⁷ |

Model columns are means over the 50 songs, except cSDR (median). For the local error the interval ends just short of zero.

| All 3,067 seconds without vocals, pooled | `nvs-p-v4` | `nvs-p-v5` |
|---|---|---|
| Instruments removed | 34 s (1.11 %) | 30 s (0.98 %) |
| Instruments removed, louder | 15 s (0.49 %) | 16 s (0.52 %) |

![Test songs](figures/test_songs.png)

**Figure 4.** `nvs-p-v5` minus `nvs-p-v4` for each of the 50 test songs, sorted. Blue dots are improvements, red crosses are losses. Line and band: median and its 95 % bootstrap interval. *p*: exact Wilcoxon signed-rank test, Holm-corrected over the four panels.

The change has a clear direction. In every song the missing energy gets less deep, by about 1.1 dB, and in almost every song the added energy grows, by about 0.15 dB. SDR improves in most songs but only slightly. Seconds without vocals in which instruments are removed are rare with both models: 4 s fewer by the first criterion, 1 s more by the stricter one.

### 5.3 Sustained notes under the voice

This measure was built for the complaint itself. In the *true* accompaniment we look for held notes: a cell is one frequency bin (21.5 Hz) over 20 frames (200 ms), between 108 and 1787 Hz. It must stand out as a peak (≥ 6 dB above the median of the four bins on either side), be steady (standard deviation ≤ 2 dB) and lie within 40 dB of the loudest cell of its 10 s block. The choice never depends on a model, so both versions are judged on the same cells. A cell counts as overlapped when the voice in it is louder than −10 dB relative to the accompaniment, and as weakened when the output is at least 3 dB too soft, i.e. has lost about half its power or more. A note is not a cell: one note usually gives several cells, one per partial and per 200 ms. Where we write "held notes" for short, we count cells. *Flutter* is the standard deviation, over the 20 frames of the cell, of the level difference between output and truth in dB; the true accompaniment scores 0. All definitions are in [`nvs/notes.py`](../nvs/notes.py).

![Sustained notes](figures/sustained_notes.png)

**Figure 5.** Clips, one row per accompaniment (23 of 24; one has only 5 cells and is not drawn). Ticks above the axis: medians over all 24. (a) Held notes overlapped by the voice. (b) Control: held notes in cells where the voice is at least 30 dB softer than the accompaniment. (c) Flutter of the notes in (a), 90th percentile per song. The teacher is BS-RoFormer 1297.

| Median over 24 accompaniments | `nvs-p-v4` | `nvs-p-v5` | Teacher | Median change per song [95 % interval] | Better / equal / worse | *p* |
|---|---|---|---|---|---|---|
| Weakened, overlapped (%) | 18.4 | 12.5 | 9.0 | −5.72 points [−6.69, −4.46] | 23 / 1 / 0 | 2.4 × 10⁻⁷ |
| Flutter, overlapped (dB) | 3.75 | 3.12 | 2.17 | −0.29 [−0.49, −0.19] | 24 / 0 / 0 | 1.2 × 10⁻⁷ |
| Weakened, voice ≥ 30 dB softer (%) | 0.0 | 0.0 | 0.0 | 0 | 0 / 24 / 0 | |

Where the voice is at least 30 dB softer than the accompaniment, the median share of weakened cells is zero for all three models. The two groups of cells differ in more than the voice, so this is a comparison, not proof of the cause. On the 10 accompaniments from FMA, the first two rows improve by 5.3 points and 0.40 dB, in all 10. Going by the medians in the table, `nvs-p-v5` closes 63 % of the gap to the teacher in the first row and 40 % in the second one.

**Whole test songs.** The clips were used during development. The 50 test songs were not, so the same measure on them is the real check. Three songs have fewer than 20 overlapped cells and are left out; two of them have none.

![Sustained notes, test songs](figures/sustained_notes_test.png)

**Figure 6.** Test songs, whole length. (a) Share of weakened held notes and (b) flutter for each of the 47 songs with at least 20 overlapped cells, in the same order. (c) Share of weakened held notes for all models: dots are songs, large markers medians, bars 95 % bootstrap intervals of the median. *Public base* is the model we started from.

| Median over 47 songs | Public base | `nvs-p-v4` | `nvs-p-v5` | Duality | 1297 | `v5` − `v4`, median per song [95 % interval] | Better / equal / worse | *p* |
|---|---|---|---|---|---|---|---|---|
| Weakened, overlapped (%) | 16.6 | 15.1 | 9.0 | 12.9 | 7.1 | −5.00 points [−5.97, −3.81] | 45 / 1 / 1 | 5.7 × 10⁻¹⁴ |
| Flutter, overlapped (dB) | 3.82 | 3.65 | 3.17 | 3.07 | 2.27 | −0.40 [−0.48, −0.32] | 47 / 0 / 0 | 1.4 × 10⁻¹⁴ |
| Weakened, voice ≥ 30 dB softer (%) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 4 / 41 / 2 | 0.56 |
| **Excess energy, 100 to 2000 Hz (dB re voice)** | −23.7 | −23.4 | −22.2 | −25.8 | −23.2 | **+1.50 [1.01, 1.75]** | **5 / 0 / 42** | 2.1 × 10⁻¹¹ |
| **Excess energy, 2 to 4 kHz (dB re voice)** | −22.4 | −22.0 | −19.5 | −25.0 | −22.3 | **+2.67 [2.40, 2.96]** | **1 / 0 / 46** | 4.3 × 10⁻¹⁴ |
| **Excess energy, 4 to 10 kHz (dB re voice)** | −22.9 | −22.5 | −19.4 | −27.6 | −22.6 | **+3.29 [2.87, 3.59]** | **0 / 0 / 47** | 1.4 × 10⁻¹⁴ |

The result of the clips holds on songs the model was never adjusted to. In the first row `nvs-p-v5` closes about three quarters of the gap between `nvs-p-v4` and the teacher 1297, and is better than its other teacher, Duality, in 34 of 47 songs. In flutter it closes about one third. The price holds as well, and it is not small: between 2 and 10 kHz, `nvs-p-v5` leaves about 3 dB more than `nvs-p-v4` and also more than either teacher. Excess energy is defined in Section 5.5.

As a check on the missing energy of Section 5.2, whose cells differ between models, we also measured the energy that is missing in a fixed set of bins: all those between 100 Hz and 16 kHz in which the voice is above −10 dB relative to the accompaniment. Its share of the accompaniment energy there falls from 30.6 to 25.9 % (median of 50 songs; change −5.1 points, better in 47).

### 5.4 Dependence on the level of the voice

![Voice level](figures/ratio_response.png)

**Figure 7.** Clips. (a) Share of weakened held notes and (b) mean flutter against the voice-to-accompaniment ratio inside the cell. Means over songs with 95 % bootstrap intervals. (c) Distribution of the level error in all overlapped cells together, so that accompaniments with more held notes weigh more.

In the ranges where the voice is at least 15 dB softer than the instrument, the mean share of weakened cells is below 1 %. In all three models it is higher the louder the voice is:

| Voice relative to the accompaniment in the cell | `nvs-p-v4` | `nvs-p-v5` | Teacher |
|---|---|---|---|
| −10 to −5 dB | 2.9 % | 2.3 % | 0.9 % |
| 0 to 5 dB | 15.9 % | 10.4 % | 3.0 % |
| 10 to 15 dB | 43.1 % | 30.9 % | 21.5 % |
| 20 to 25 dB | 56.3 % | 45.0 % | 29.7 % |

Panel (c) shows an asymmetry that averages hide. Of the 5,083 overlapped cells, 39.6 % are at least 1 dB too soft in `nvs-p-v4`, and only 3.1 % at least 1 dB too loud. In `nvs-p-v5` it is 31.4 % and 4.7 %. Even the teacher errs mostly on the soft side (22.2 % and 4.1 %).

### 5.5 Where in the spectrum

![Bands](figures/bands.png)

**Figure 8.** Clips, third-octave bands, medians over songs with 95 % bootstrap intervals. (a) Accompaniment energy missing where the voice overlaps it. (b) Excess energy where the voice is at least 10 dB louder than the accompaniment.

*Excess energy* is $`\sum \max(|\hat A|^2 - |A|^2,\ 0) / \sum |V|^2`$ over all bins of a band in which the voice $`V`$ is at least 10 dB louder than the accompaniment and within 50 dB of its loudest bin. *Missing* energy is $`\sum \max(|A|^2 - |\hat A|^2,\ 0) / \sum |A|^2`$ over the bins in which the voice is above −10 dB relative to the accompaniment and the accompaniment is within 60 dB of its loudest bin. Neither is the *added* or *missing energy* of Section 5.2, which averages decibels per cell.

Panel (b) is the price. Relative to `nvs-p-v4`, excess energy in voice-dominated bins grows by 1.2 dB [0.8, 1.4] between 100 and 2000 Hz, 3.1 dB [2.4, 4.1] between 2 and 4 kHz, and 3.7 dB [2.3, 4.4] between 4 and 10 kHz. On these clips it stays 26 to 27 dB below the voice; on whole songs only 19 to 22 dB (Section 5.3). Whether it is audible in the accompaniment was not tested. Excess energy is a stand-in for leftover voice: it cannot tell voice from any other added sound.

![Spectrograms](figures/spectrogram.png)

**Figure 9.** Two passages, picked by a fixed rule. Among the songs with at least 50 overlapped cells: left, the one whose drop in weakened cells is closest to the median; right, the one with the largest drop. Within each song: the clip with the most overlapped cells, and its 5 s with the most of them. (a, b) True accompaniment. (c to h) Output minus truth, blue too weak, red too strong. The percentages cover all clips of the song, not only the 5 s shown.

### 5.6 What each stage contributes

![Stages](figures/stages.png)

**Figure 10.** Measurements on the 14 validation songs after every stage. The blue line leads to the release; squares are steps of weight arithmetic without training. Gray dots are runs that enter only through an average (unlabelled: the three runs behind `mean70`). (a) Mean level errors. (b) Weakened cells and excess energy, medians of the 13 songs with at least 20 overlapped cells. (c) Leaked half-second cells and mean vocal SDR. Lower left is better in (a) and (b), upper left in (c).

| Stage | Weakened (%) | Missing (dB) | Treble loss (dB) | Added (dB) | Excess < 2 kHz (dB) | Excess 2 to 4 kHz (dB) | Excess > 4 kHz (dB) | Leaked half seconds | Vocal SDR (dB) |
|---|---|---|---|---|---|---|---|---|---|
| Public base | 16.0 | 4.37 | 6.78 | 1.59 | −24.9 | −22.9 | −26.0 | 357 | 11.34 |
| `mean70` | 13.2 | 4.02 | 6.16 | 1.52 | −24.6 | −23.8 | −24.7 | 274 | 11.52 |
| `mhh` | 7.7 | 3.71 | 5.74 | 1.62 | −22.7 | −20.8 | −23.3 | 353 | 11.47 |
| `e45c_dip` | 6.8 | 2.63 | 2.06 | 1.84 | −22.1 | −18.8 | −19.5 | 624 | 11.46 |
| `d80c` | 7.7 | 2.86 | 2.89 | 1.75 | −22.8 | −19.7 | −20.9 | 508 | 11.53 |
| `e46c_l0` | 6.4 | 2.68 | 2.07 | 1.79 | −22.9 | −20.1 | −19.5 | 306 | 11.58 |
| `no23c` | 6.8 | 2.77 | 2.44 | 1.74 | −22.9 | −20.4 | −20.5 | 299 | 11.60 |
| **`e60c`** = `nvs-p-v5` | 7.9 | 2.88 | 2.44 | 1.68 | −23.4 | −20.4 | −20.5 | 295 | 11.63 |
| `nvs-p-v4` | 14.2 | 4.17 | 6.51 | 1.58 | −24.9 | −24.2 | −25.5 | 365 | 11.47 |

*Leaked half seconds* counts half-second cells in which the leftover voice lifts the accompaniment by more than 0.9 dB, summed over four window positions ([`leaked_phrases.py`](../scripts/eval/leaked_phrases.py)). One phrase can fill several cells, and we have not tested whether 0.9 dB is where a listener begins to notice. Of about 40,000 cells, `e60c` has 70 fewer above the limit than `nvs-p-v4`, with a 95 % interval from 233 fewer to 25 more (whole songs redrawn). In every row more than half of them come from a single song, so these counts are rough ([counts per song](../repro/results/leaked_phrases_stages.json)). The bounds of the excess bands are 100 Hz and 10 kHz.

**How to read this.** We used these 14 songs to choose stages and factors, so the numbers may be too favourable; the independent test is in Sections 5.2 and 5.3. No stage was repeated with another random seed. The stages also build on each other. The table shows what happened in this order, not what one loss would do alone. The changes below are medians of the differences per song from one stage to the next. They can differ from the difference of two table entries, even in sign. Only the leaked half seconds are compared as totals. The raw values are in [`repro/results`](../repro/results); [`merge_stages.py`](../repro/merge_stages.py) collects them.

- **`mean70`, better labels and dry vocals.** The only step that lowers missing energy (−0.31 dB) and raises SDR (+0.15 dB) in all 14 songs. Weakened cells fall in 12 of 13 songs (median −2.7 points). Excess energy rises by 0.3 to 1.2 dB.
- **`mhh`, the largest drop in weakened cells.** They fall in all 13 songs (median −6.9 points). It is also the step with the largest rise in excess energy below 4 kHz: 2.2 dB below 2 kHz and 2.0 dB from 2 to 4 kHz. Two runs are averaged in it. `e38_adv`, with the penalties and the discriminator, goes further in both directions (6.1 % weakened, −21.9 dB excess below 2 kHz). `e43_gap` has no such penalty, only windows on which the error of the second teacher is at least 2 dB lower than that of the student, and still improves all 13 songs, to 8.7 %. So held notes can improve without the penalties. How much each of the two runs contributes to `mhh` we cannot say, because they differ in more than that.
- **`e45c_dip`, the loss on the worst level errors.** Missing energy (−1.0 dB) and treble loss (−4.1 dB) fall in all 14 songs. Weakened cells fall by only another 1.7 points. The price in the treble arrives in the same step: excess energy above 4 kHz rises by 3.4 dB, and added energy rises in all 14 songs (+0.20 dB). Leaked half seconds jump from 353 to 624.
- **`d80c`, the weights moved a fifth of the way back to `mean70`.** Missing energy (+0.20 dB) and treble loss (+0.89 dB) rise in all 14 songs. There are 0.9 points more weakened cells, 0.6 to 1.0 dB less excess energy, 116 fewer leaked half seconds, 0.06 dB more SDR.
- **`e46c_l0`, fresh windows, and `no23c`, layers 2 and 3 reset.** Leaked half seconds fall from 508 to 306 with the fresh windows. Resetting layers 2 and 3 to `mean70` changes little here (299), whereas in the first version of these stages it had lowered the count from 408 to 307 ([E52](experiments.md)). After both, the mean level errors are slightly lower and the mean SDR is higher than in `d80c`.
- **`e60c`, real songs.** This step goes the other way. Weakened cells rise in all 13 songs (median +1.6 points) and missing energy in all 14 (+0.11 dB), while excess energy below 2 kHz falls in all 13 (−0.55 dB). SDR rises in 12 of 14 (+0.04 dB). Leaked half seconds hardly change (295). Above 2 kHz the output stays the same (all differences below 0.00001 dB), because those output heads are not trained.

Judged by weakened cells alone, `e46c_l0` or `no23c` would have been the better model to release: both have fewer than `e60c` in all 13 songs. We kept the last stage because in its first version (`e60`) our listener preferred the cleaner result, while the audio language model preferred the fuller one ([E60](experiments.md)). That is one person's choice between two faults, not a measurement.

### 5.7 Blind listening

![Blind test](figures/listening.png)

**Figure 11.** (a) Votes on 12 songs. (b) The same votes against the difference in vocal SDR of each excerpt.

One listener compared `e60` with `nvs-p-v4` on 12 songs, one 12 s excerpt each. For every excerpt the original accompaniment and the two versions, named A and B, could be switched while playing and repeated at will. The question was which version the listener preferred; "equally good", "equally bad" and "no difference" counted as ties. Two boxes could be ticked for either version: voice left over, and instruments dull, fluttering or thin.

- **Excerpts.** In six songs the position was random. In the other six it was where the two versions differ most, whichever is better. Both halves came out the same: five wins and one tie.
- **Hiding.** Loudness was matched to within 0.02 LU, all files had the same length, size and format without tags, and `e60` was A in six trials and B in six. The key was not opened before the answers were in.
- **Rule**, written down before listening: at least 10 wins in the 12 songs, and at most one of three repeated trials with a reversed preference.

`e60` won 10 songs, two were ties, `nvs-p-v4` won none. If the 10 decided trials were independent and both versions equally good, a result this one-sided would have a probability of 0.002 (two-sided binomial test). The exact 95 % interval for the share of `e60` among decided trials is 69 to 100 %. In the three repeats with sides swapped, which are not counted above, two votes were the same and one became a tie. The box for dull, fluttering or thin instruments was ticked three times, always for `nvs-p-v4`; the one for leftover voice never.

What this does **not** show:

- `e60` is not the released model. It used FMA tracks under CC BY-SA; the stages after `mhh` were then trained again without them. On the clips, medians of our level measures differ by at most 0.03 dB between the two, but nobody has compared them blind.
- One listener, who also directs this project and had heard earlier versions, and 12 songs of this listener's choice. The versions were hidden, but the wish for a better model was not. The result says little about other people or genres.
- The player had flaws, found afterwards: a click or a small jump in time could occur when switching. Its code treats A and B alike, but we have not checked whether the flaws were equally audible with both versions. Ten wins is exactly the limit of the rule.
- The excerpts were rendered on a PC, not by the phone runtime.

Panel (b) is worth a look: in three of the ten wins, vocal SDR had not improved at all.

### 5.8 On the phone

![Phone](figures/phone.png)

**Figure 12.** (a) Speed and (b) energy over idle of the whole phone, screen off, unplugged. Bars are medians, dots single runs. Measured with the weights of earlier Ultra models, which have the same graph.

![Runtime](figures/runtime.png)

**Figure 13.** OnePlus 15. (a) NPU time by operator before and after the new attention kernel (`nvs-p-v2` weights). (b) Network time in three alternating rounds (`e60` weights). (c) Distance between the output on the phone and the 32-bit PyTorch output for one window each of three public clips (`nvs-p-v5`).

Band attention consists of 384 small problems per call (48 time steps, 8 heads), each with 52 queries and 52 keys (Section 2). The stock kernels spend most of their time moving data for them. The new kernel gives each thread one whole problem, loads it into on-chip memory once, and prefetches the next. With the weights of `nvs-p-v2`, band attention drops from 108 to 55 ms. In a separate run with the weights of `e60`, the network time of a window drops from 524 to 456 ms (13 %). In the three windows of panel (c), the output of the 8-bit CPU version differs from the 32-bit one by an error 38 to 40 dB below the vocals, that of the 16-bit NPU version by one 64 to 65 dB below. For a rough comparison: on the 50 test songs the error of the model itself is 11 dB below the vocals on average. This is a check on three windows, not a listening test.

On phones with SME but without SME2, a rewritten packing step gives byte-identical results with 7.3 % fewer cycles on one thread. With four threads we measured no reliable difference.

## 6. Why it may sound better

The listening test compared `e60` with `nvs-p-v4`; the test songs compare `nvs-p-v5` with `nvs-p-v4`. On the clips, the medians of our level measures are nearly the same for `e60` and `nvs-p-v5`. If that also holds for the 12 excerpts, which we have not measured for `nvs-p-v5`, four observations fit together:

1. **What got better matches what was criticised.** The only fault the listener ticked was "dull, fluttering or thin", three times, always for `nvs-p-v4`. Treble loss, weakened held notes and flutter, the measures closest to those words, all shrink.
2. **It got better nearly everywhere.** Missing energy is less deep in all 50 test songs. In the 47 songs with at least 20 overlapped cells, fewer cells are weakened in 45 and flutter shrinks in all (Figure 6). An improvement in a few songs only would have been easy to miss in 12 excerpts.
3. **What got worse was not ticked.** More energy is left where the voice is loud, but the box "voice left over" stayed empty. We do not know whether the listener noticed any. In a karaoke mode the user's own voice may cover some of it; we have not tested that.
4. **SDR hardly shows it.** Mean vocal SDR rose by 0.10 dB. We did not measure which part of that comes from held notes.

This is an explanation that fits the data, not one that the data prove. The test compared two complete models that differ in many ways, so it cannot say which difference decided the votes. Leftover voice can also fill part of a hole, so not all of the gain in level has to be better preserved instruments.

## 7. Limits

**Of the model**

- More energy is left where the voice dominates, most of all between 2 and 10 kHz: about 3 dB more than in `nvs-p-v4`, and more than in either teacher (Section 5.3). Listeners who care more about a trace of voice than about full instruments may prefer `nvs-p-v4`.
- Flutter is reduced, not gone. On the clips the teacher, with about ten times the computation, reaches 2.2 dB where we reach 3.1 dB.
- A chopped, sampled voice can stay in completely, above all when it sounds like an instrument.
- Several further attempts to reduce flutter at the same cost failed ([E61 to E67, E73](experiments.md)). We do not know whether that is a limit of the size of the model or of our training.

**Of the evidence**

- The released model has not been compared with `nvs-p-v4` in a blind test. The one test we have concerns its predecessor, one listener and 12 songs.
- The training was adjusted on 14 validation songs and the 61 clips over many experiments. Results on them are optimistic; the 50 test songs are the fair comparison. They are mostly English pop and rock.
- Every recipe was trained once. The intervals do not cover how much a second training with another random seed would differ.
- The training loss $`L_\text{dip}`$ was chosen with scores from an audio language model, and the hard examples `ok.json` were checked by the same model on one 12 s excerpt per song. No person has verified either.
- Level measures cannot tell a recovered instrument from leftover voice that fills the gap.
- Overlap between our test songs and the unknown training data of the second teacher cannot be ruled out. The public model we start from may have seen songs we use as well.
- Nobody has rated the result while singing along. Heat and speed over a long session on a phone have not been measured.

## 8. Reproducing this

There are three levels, and they need different things.

| | Needs | Where |
|---|---|---|
| Draw the figures and recompute the statistics | This repository only, no GPU, no audio (Figure 9 needs the audio of two clips) | [`repro/figures`](../repro/figures), [`repro/stats.py`](../repro/stats.py), [`repro/results`](../repro/results) |
| Measure the models again | MUSDB18-HQ, a CUDA GPU and the PyTorch checkpoints. The app's release holds `nvs-p-v5` and `nvs-p-v4` only in the formats of the phone, so the checkpoints have to be trained first; the public base and both teachers are downloads. The 33 mixed clips also need the FMA and dry-vocal recordings | [`scripts/eval`](../scripts/eval) |
| Train the model again | All downloads of [training.md](training.md), about 8 hours on an RTX 5070 Ti once the data is prepared (5.5 of them training) | [`scripts/train/reproduce_v5.py`](../scripts/train/reproduce_v5.py) |

[training.md](training.md) lists every download with its checksum, the steps that prepare the data, and the settings of every stage. [`repro/lists`](../repro/lists) holds the track lists. The weights of `nvs-p-v5` and `nvs-p-v4` are in the releases `vocal-separation-v4` and `-v3` of the app, with their checksums in the manifest of each release. `e60` is not published. The votes of the listening test are in [`blind_test.json`](../repro/results/blind_test.json) without titles, because the songs are the listener's own and cannot be shared.

## References

1. J.-C. Wang, W.-T. Lu, M. Won. Mel-Band RoFormer for Music Source Separation. arXiv:2310.01809, 2023.
2. V. Popelenkov. mel-band-roformer-duality-student. Hugging Face, `musetric/mel-band-roformer-duality-student`, Apache-2.0.
3. M. Defferrard, K. Benzi, P. Vandergheynst, X. Bresson. FMA: A Dataset for Music Analysis. ISMIR 2017.
4. Y. Zhang et al. GTSinger: A Global Multi-Technique Singing Corpus with Realistic Music Scores for All Singing Tasks. NeurIPS 2024 Datasets and Benchmarks.
5. L. Zhang et al. M4Singer: A Multi-Style, Multi-Singer and Musical Score Provided Mandarin Singing Corpus. NeurIPS 2022 Datasets and Benchmarks.
6. Z. Rafii, A. Liutkus, F.-R. Stöter, S. I. Mimilakis, R. Bittner. MUSDB18-HQ, an uncompressed version of MUSDB18. Zenodo, doi:10.5281/zenodo.3338373, 2019.
7. Aname-Tommy. Mel-Band-Roformer_Duality. Hugging Face, Apache-2.0.
8. BS-RoFormer Viperx 1297, distributed with Ultimate Vocal Remover. Architecture: W.-T. Lu, J.-C. Wang, Q. Kong, Y.-N. Hung. Music Source Separation with Band-Split RoPE Transformer. arXiv:2309.02612, 2023.
