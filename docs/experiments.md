# Experiment summary

The full lab notebook is not in this repository. This page keeps the question and the answer of every numbered experiment, including the ones that failed. The numbers (E33, E45, ...) are the ones used in code comments.

How to read it:

- **Test songs** are the 50 songs of the MUSDB18-HQ test part, used only for reporting. **Validation songs** are the 14 official validation songs of its training part, used to choose.
- **Vocal SDR** is computed once per whole song and averaged over songs, unless a line says otherwise.
- **Rated by a model** means that an audio language model (gpt-6.3-astra) scored loudness-matched excerpts from 0 to 100 without knowing which system made them. We use it to find obvious damage. It is not a person, and it disagreed with our listener at least once (E60).
- Unless a line says so, conclusions rest on measurements, not on listening.

## Standard tier, runtime and the first Ultra models

| No. | Question | Answer |
|---|---|---|
| E1, E2 | Structure and cost of a small model | Most of the cost is attention in the bottleneck. After three operators were rewritten, XNNPACK takes the whole graph in one piece, about 35 % faster |
| E3 | ONNX Runtime or ExecuTorch on the phone | ExecuTorch is 1.5 to 2.2 times faster, adds a fifth to a third of the memory, and its library is 4 times smaller |
| E5 | Does the pipeline train at all | Training, resuming and evaluation work on synthetic data |
| E6 | First teacher | Duality reaches a mean vocal SDR of 11.89 dB on the test songs |
| E11 | Standard tier, full training | 290,000 steps, 7.69 dB on the test songs |
| E12, E15, E17 | A larger Standard tier | Less gain than hoped and unstable training. Dropped, code not included |
| E16 | How much should windows overlap | 12 % and 50 % differ by about 0.05 dB, so playback uses a small overlap |
| E18 | Against public models | The Standard tier does not win on quality; its advantage is cost |
| E20 | Can the public pruned model run on a phone | Yes, in real time on the CPU after an equivalent rewrite of the graph. It became the Ultra tier |
| E21 | Less energy for Ultra | 8-bit linear layers plus equivalent rewrites. Pruning further cost quality and was not used |
| E22, E23 | Where the noise in the accompaniment comes from | Partly leftovers where the voice is loud and the instruments are soft, partly instruments taken for a voice |
| E24, E25 | Energy of the whole phone, and window length | Going from 5.1 to 7.7 s windows makes the overlap a smaller share: less energy per second of audio and better quality |
| E26 | A model between the two tiers | None was a better deal than Ultra. Code not included |
| E27 | Fine-tuning Ultra | More complete accompaniment in 47 of 50 test songs, leftovers not reduced |
| E28 | NPU | ggml's Hexagon backend: about 3 times the speed of the CPU at about 40 % of its energy |
| E29 | Instruments removed where nobody sings | Mining the passages that go wrong, training on them, then averaging with the start: 1.63 % to 1.04 % of the seconds without vocals, nothing else worse. This is `nvs-p-v4` |
| E30 | Snapdragon 8 Gen 3 | The CPU is just fast enough, the NPU runs at 9.3 to 9.5 times real time with a fifth of the energy |
| E31 | Noise in soft piano with a female voice | It comes from the model, not from playback |

## From v4 to v5

| No. | Question | Answer |
|---|---|---|
| E32 | A second teacher | BS-RoFormer 1297 scores 0.55 dB more than Duality but removes more instruments where nobody sings, so it cannot replace it |
| E33 | Labels fused from two teachers, plus dry studio vocals | +0.05 dB on the validation songs, mostly inaudible. 70 % of the mean change of three such runs is `mean70`, the base of everything below |
| E34 | An audio language model as a blind listener | It finds clear differences and answers "same" to small ones. Usable only with a fresh session per question, random order and a control with a known answer |
| E35 | Smoothing the accompaniment afterwards | Fills gaps but brings the voice back. Not better in blind listening, dropped |
| E36 | A loss on compressed magnitudes | Missing accompaniment 4.18 to 2.84 dB, leftovers 1.58 to 1.81 dB: one traded for the other. Averages per band hide the damage: some loud partials collapse entirely, 10 % of them in the audible piano passage, 26 % in the guitar passage |
| E37 | A penalty for collapsed partials (`hole_loss`) | Works, but the model fills the holes with voice. It needs the opposite penalty for extra energy (`spill_loss`) next to it |
| E38 | A discriminator on the accompaniment (`e38_adv`) | With both penalties: less lost, more left over. It settles at a new balance within 500 steps; training longer changes nothing. Our listener still heard dirt, so not released |
| E39 | Can a model of this size learn a clean result at all | Training only on dry vocals over soft accompaniment did not get beyond the same trade |
| E40 | One mask per 10 ms instead of per 20 ms | Not the cause. 8.2 % more computation for about 0.1 dB, not used |
| E41, E74 | CPU: quantizing and packing the inputs of matrix products | It took 17 to 19 % of the time. A streaming-SVE version (SME2, later SME1) gives identical bytes and is 1.5 to 1.8 times faster; the whole model needs 7.3 % fewer cycles on a phone with SME1 |
| E42 | Where the dirt is | 87 % of this error is on instrument partials within 50 Hz of a vocal partial. Merging of frames in the middle layers is not the cause |
| E43 | Train only where the large teacher is clearly better (`e43_gap`) | 2000 of 9577 windows kept. Better in blind rating, but it removed instruments in 3.03 % of the seconds without vocals, because every stored clip had vocals. True stems teach at least as well as the output of the teacher |
| E45 | A loss on the worst 5 % of level errors (`dip_loss`), plus 400 clips without vocals | The largest single step: these errors fall by 2.4 dB, no false removal, rated +9.4 of 100 by a model (27 of 30 excerpts). 80 % of the change keeps most of it and wins back SDR |
| E46 | Fresh random windows, with and without a penalty on leaks | Fresh windows help (SDR 11.522 to 11.550) and make mining unnecessary. The leak penalty made things worse |
| E47 | Penalize wrong content instead of wrong level | Best SDR (11.588) and lowest error, but rated 2.9 lower. The ear follows level holes more than total error |
| E48 | A whole night of the same | Stopped after five minutes: one excerpt fell from 88 to 49, because a sampled, chopped voice was left in. Averages did not show it. Since then every model is checked for leaked phrases (`scripts/eval/leaked_phrases.py`) |
| E49 | Teach sampled voices directly | Synthesizers were then taken for voices: 2.02 % false removal. Dropped |
| E50, E51 | Mine the leaked phrases | Learned the training windows, no gain on new songs. Whether a phrase leaks depends on where the window starts, so it has to be measured at four offsets |
| E52 | Which part of the network does what | Adding the change of single parts: layers 2 and 3 bring leaked phrases and hardly anything else. Without them (`no23`): 307 instead of 408 leaked half seconds, and the level errors stay |
| E53, E54 | Real songs answered by the teacher | Far fewer leaked phrases (241 to 258), but the teacher's own false removals are learned too when all layers train |
| E56, E58 | Losses on colliding partials and on audible error | The first one thins the accompaniment, the second one changes nothing |
| E59, E60 | Real songs, only where both teachers agree, only the output heads below 2 kHz | Audible leftovers -0.45 points, thinned accompaniment +0.22 points. The language model preferred the fuller `no23`, our listener preferred the cleaner `e60`. The listener decided |
| E61 to E67 | Several ways to reduce flutter and leftovers further | None passed the limits written down before training. The flutter is the model pushing down steady notes with every syllable, like a side-chain compressor. Where it happens can be found, but a small corrector did not learn the correction |
| E68 | Blind test, `e60` against `nvs-p-v4`, one listener | 10 wins, 0 losses, 2 ties |
| E70, E72 | NPU attention | A kernel that keeps one whole small problem in on-chip memory: band attention 108 to 55 ms, a whole window about 12 % faster |
| E71 | The same recipe without ShareAlike tracks | GTSinger and M4Singer are CC BY-NC-SA, so FMA tracks under CC BY-SA must not be in the same training. Stages after `mhh` were trained again: `e60c`, within 0.03 dB of `e60` on every listening measure. This is `nvs-p-v5` |
| E73 | A loss on the complex error of sustained partials | No difference to the control run with the same number of steps. Set to 20 % of the main gradient at the output, the new loss had only about 9 % at the masks and hardly fell in training. Relaxing the hole penalty keeps 0.1 dB more of the instruments and leaves as much more voice in. Neither passed |
| E77 | Why v5 sounds better | See [report.md](report.md) |
| E78 | All stages measured again with the same tools | `mhh` helps held notes most, `e45c_dip` the treble, and the last stage gives part of the gain back for a cleaner result. See Section 5.6 of [report.md](report.md) |

## Lessons that are not tied to this model

- A gain of 0.05 dB in mean SDR is inaudible. In E47 the model with the better SDR sounded worse; in E68 the clear winner had between -0.03 and +0.37 dB.
- Write the limits down before looking at the results. More than once we would have shipped a worse model by picking the measure that suited it.
- Look at the worst moments and at single songs. The failure in E48 was one phrase in one song.
- Averaging two sets of weights costs no training and was often better than either.
- Rescale every extra loss to a fixed multiple of the gradient of the main loss. The size of the loss value says nothing.
- For speed and energy on a phone: screen off, charger unplugged, runs interleaved. With the screen on, the slowest run can take 1.6 times the median.
