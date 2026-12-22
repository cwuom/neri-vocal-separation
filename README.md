# neri-vocal-separation

Splits a song into vocals and accompaniment in real time on a phone. This is the model code behind the karaoke mode of [NeriPlayer](https://github.com/cwuom/NeriPlayer): data, training, evaluation, export, and the CPU and Qualcomm NPU runtimes.

The network only estimates the vocals. The accompaniment is the song minus the vocals, so the two always add up to the original.

- [Technical report](docs/report.md): method, results with intervals and tests, limits
- [Training guide](docs/training.md): rebuild the released model from public files
- [Experiment summary](docs/experiments.md): every experiment, including the ones that failed

## Models

| | Standard, `nvs-m-v1` | Ultra, `nvs-p-v5` |
|---|---|---|
| Structure | Small convolutional network with a little attention ([nvs/model.py](nvs/model.py)) | A public pruned Mel-Band RoFormer, fine-tuned ([nvs/ultra.py](nvs/ultra.py)) |
| Parameters | 6.6 M | 105 M |
| Cost per second of audio | 4.6 GMAC | 50.7 GMAC |
| File | 27 MB, 32 bit | 109 MB for the CPU (8 bit), 210 MB for the NPU (16 bit) |
| Vocal SDR, mean of 50 test songs | 7.69 dB | 10.90 dB |

Test songs are those of MUSDB18-HQ. SDR is computed once per whole song and then averaged. Many papers report the median over one-second pieces instead (cSDR); for `nvs-p-v5` that is 10.77 dB.

![Paired results on the 50 test songs](docs/figures/test_songs.png)

*`nvs-p-v5` minus `nvs-p-v4` on every test song. Less accompaniment is lost in all 50; the price is slightly more added energy. Details are in the [report](docs/report.md).*

Speed and energy, Ultra tier, screen off. Energy is what the whole phone uses over idle.

| Phone | Runs on | Speed | Energy per second of audio |
|---|---|---|---|
| OnePlus 15 (Snapdragon 8 Elite Gen 5) | NPU | 13.4 × real time | 0.21 J |
| | CPU, 1 thread | 4.2 × | 0.51 J |
| Xiaomi 14 Pro (Snapdragon 8 Gen 3) | NPU | 9.5 × | 0.42 J |
| | CPU, 2 threads | 3.1 × | 1.90 J |

## Use it

The repository has no weights. They are in the release [vocal-separation-v4](https://github.com/cwuom/NeriPlayer/releases/tag/vocal-separation-v4) of NeriPlayer.

```bash
pip install -e ".[export]"
```

```bash
python scripts/separate.py song.flac --model nvs-p-v5.pte
```

This writes `song_vocals.wav` and `song_accompaniment.wav` at the sample rate of the input. Your own `.pt` checkpoints work with the same command and use the GPU if there is one; Ultra checkpoints also need `pip install -e ".[train]"`.

## Reproduce it

```bash
pip install -e ".[train,teacher,export,test]"
```

```bash
python scripts/data/install_lists.py
```

After the downloads of the [training guide](docs/training.md), one command runs all stages, about 8 hours on an RTX 5070 Ti:

```bash
python scripts/train/reproduce_v5.py
```

The figures need no GPU and no audio, except the spectrograms:

```bash
python repro/figures/quality.py && python repro/figures/method.py && python repro/figures/system.py && python repro/figures/stages.py
```

## Folders

| Folder | Content |
|---|---|
| `nvs/` | Models, transforms, losses, data loading, measures |
| `scripts/data/` | Download, licence filter, teacher labels, mining, synthetic validation set |
| `scripts/train/` | `reproduce_v5.py` runs the released recipe; `ultra.py`, `finetune.py` and `standard.py` are the trainers; `combine.py` adds and scales weight changes |
| `scripts/eval/` | `songs.py` for whole songs, `sustained_notes.py` for held notes under the voice, `leaked_phrases.py`, `accompaniment.py` for listening clips |
| `scripts/export/` | Export to `.pte`, error checks, release files |
| `repro/` | Track lists, training logs, raw results and the code of all figures |
| `cpu/` | ExecuTorch build with a faster packing step for phones with SME |
| `npu/` | Ultra tier on Qualcomm NPUs through the Hexagon backend of ggml |
| `android/stft/`, `android/bench/` | The transform used on the phone (C++), and tools that measure speed and energy |

## Tests

```bash
python -m pytest
```

```bash
cmake -S android/stft -B build/stft && cmake --build build/stft && ctest --test-dir build/stft
```

## Known limits

- Where the voice is loud and the instruments are soft, the accompaniment of the Ultra tier still has small leftovers and gaps. Teachers with four to ten times the computation have them too, only fewer.
- `nvs-p-v5` leaves a little more energy where only the voice sounds than `nvs-p-v4`: 1.2 dB more between 100 and 2000 Hz, 3.1 dB between 2 and 4 kHz, 3.7 dB above. On the clips it is 26 to 27 dB below the voice, on whole songs about 19 to 22 dB. How audible that is was not tested.
- Rap and heavily processed or chopped vocals sometimes stay in the accompaniment.
- Without the vocals a song is quieter, by about 4.7 dB in passages with a prominent voice. That is easily heard as a thinner accompaniment.
- Evaluation is mostly English pop and rock. The blind test had one listener.

## How this was made

Most of the code, the experiment scripts, the analysis and the documentation were written by Claude (Anthropic), used through Claude Code and directed by cwuom, who set the goals and limits, decided which data may be used, listened to the models on a phone, was the listener of the blind test, and decided what was released.

GPT-6.3 Astra (OpenAI) reviewed plans, losses and conclusions, and judged short clips during development, among them the hard examples in `ok.json`. Advice was measured before it was used.

Nobody outside the project has repeated the results yet.

## Cite

See [CITATION.cff](CITATION.cff), or use "Cite this repository" on GitHub. Version 5.0.0 is archived on Zenodo:

> cwuom. *Neri Vocal Separation: On-Device Separation of Vocals and Accompaniment* (version 5.0.0). Zenodo, 2026. [doi:10.5281/zenodo.25507511](https://doi.org/10.5281/zenodo.25507511)

[doi:10.5281/zenodo.25507510](https://doi.org/10.5281/zenodo.25507510) always leads to the newest version.

## Licence

Code: [GPL-3.0](LICENSE). Weights of `nvs-p-v5`: CC BY-NC-SA 4.0, no commercial use, because of MUSDB18-HQ, GTSinger and M4Singer. Third-party code, models and data have their own terms, see [THIRD_PARTY.md](THIRD_PARTY.md).
