# Training guide

How to rebuild `nvs-p-v5`, the released Ultra model, from public files. All commands run from the root of the repository. Data goes to `data/`, results go to `runs/`. Every script explains itself at the top.

What you need: one NVIDIA GPU with 16 GB (we used an RTX 5070 Ti), about 200 GB of disk, Python 3.12. We trained on Windows with PyTorch 2.14.1 and CUDA 13.0.

| Part | Time on our machine |
|---|---|
| Labelling the whole FMA selection with the first teacher | 14.8 h |
| The seven training runs of the recipe | 5.5 h (from the logs, see `repro/results/training_logs.json`) |
| Mining, weight arithmetic and validation in between | about 2 h, not measured exactly |

## 1. Install

```bash
pip install -e ".[train,teacher,export,test]"
```

```bash
python -m pytest
```

## 2. Files to download yourself

Weights are only ever read as tensors; code inside checkpoint files is never run. Sources and licences are in [THIRD_PARTY.md](../THIRD_PARTY.md).

| What | Where it goes | SHA-256 |
|---|---|---|
| Public pruned model, `model.safetensors` and `config.yaml` ([musetric/mel-band-roformer-duality-student](https://huggingface.co/musetric/mel-band-roformer-duality-student)) | `data/musetric-student/` | `1cf7f6892980477363d34ffd1319cd209a009c2e4f352705af2122ce977536c3` |
| First teacher, `duality_v1.ckpt` ([Mel-Band-Roformer_Duality](https://huggingface.co/Aname-Tommy/Mel-Band-Roformer_Duality)) | `data/teacher/` | `69c244e76d7142a948f0d41c67e293112ba84f12a28c89d24b22a3fecd9ef79e` |
| its `config_v1.yaml` | `data/teacher/` | `3b39a127b806fbbe2dd6880c6bf9b5e96174750c1cf86698d466480821bc7153` |
| Second teacher, BS-RoFormer Viperx 1297, from the model list of Ultimate Vocal Remover, saved as `bs1297.ckpt` | `data/uvr/` | `5b84f37e8d444c8cb30c79d77f613a41c05868ff9c9ac6c7049c00aefae115aa` |
| its configuration, saved as `bs1297.yaml` | `data/uvr/` | `2bfdd16c656bd9519aba757cc4f8834b7ede675eb1e00ec4772d74ae1c41af7f` |
| `attend.py`, `bs_roformer.py`, `mel_band_roformer.py` from [Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training), folder `models/bs_roformer/` | `third_party/msst/models/bs_roformer/` | |
| [FMA](https://github.com/mdeff/fma) metadata, `tracks.csv` | `data/fma/meta/fma_metadata/` | |
| [GTSinger](https://github.com/AaronZ345/GTSinger) (Chinese, English, Japanese) and [M4Singer](https://github.com/M4Singer/M4Singer), after accepting their terms | any folder with `gtsinger/` and `m4singer.zip` | |

## 3. Data

Put the lists of the released model in place first. They hold track ids, relative paths, loudness per second and licences, no audio:

```bash
python scripts/data/install_lists.py
```

| List | Entries | Use |
|---|---|---|
| `fma_full` | 10,960 FMA tracks, of which 8,014 train the released model | The 2,787 tracks under ShareAlike licences are dropped when the list is read, the rest is validation |
| `musdb_train` | 86 songs, plus 14 for validation | True stems |
| `singers` | 1,706 recordings, plus 205 of four held-out singers | Dry studio vocals |
| `v5_new` | 1,457 clips of 31 s | Vocals labelled by both teachers together |
| `v5_clean`, `v6_clean` | 1,070 and 2,236 clips | Accompaniment in which neither teacher hears a voice |
| `soft_dev` | 39 clips of 24 s | Validation: held-out singers over soft accompaniment |
| `pu_b`, `ok` (in `data/hard/`) | 729 s from 88 songs | Instruments that a model took for a voice |

Then fetch the audio and make the labels.

**FMA, audio.** The tracks are taken one by one out of the public archive, about 80 GB.

```bash
python scripts/data/select_fma.py --tracks data/fma/meta/fma_metadata/tracks.csv --zip-prefix fma_full --audio-dir fma_full/audio --name fma_full --id-prefix fmafull --out-dir data/select
```

```bash
python scripts/data/fetch.py zip-get https://os.unil.cloud.switch.ch/fma/fma_full.zip --members data/select/fma_full_members.txt --out data/fma_full/audio
```

**FMA, labels of the first teacher.** This writes `data/pseudo_full/`. The new manifest goes to its own folder so that the released one stays.

```bash
python scripts/data/label.py --sources data/manifests/fma_full_sources.jsonl --out data/select/fma_full.jsonl --pseudo-dir pseudo_full --ckpt data/teacher/duality_v1.ckpt --config data/teacher/config_v1.yaml --amp --check-seek
```

**MUSDB18-HQ.** The first command takes the mixtures and vocals of the training part. The other two take the test part, which only the final numbers need.

```bash
python scripts/data/musdb.py
```

```bash
python scripts/data/fetch.py zip-list https://zenodo.org/records/3338373/files/musdb18hq.zip --match test/ --ends /mixture.wav /vocals.wav --show 0 --save data/musdb18hq/members_test.txt
```

```bash
python scripts/data/fetch.py zip-get https://zenodo.org/records/3338373/files/musdb18hq.zip --members data/musdb18hq/members_test.txt --out data/musdb18hq --conns 8
```

**Dry vocals:**

```bash
python scripts/data/singers.py --src /path/to/singers --workers 6
```

**Labels of both teachers.** `sparse.py` finds soft passages without drums. `relabel.py` runs the second teacher and combines both: the mean of the two below 4 kHz, the second teacher alone above 7 kHz, and silence wherever either of them says that nobody sings. The rule is in `nvs/fuse.py`.

```bash
python scripts/data/sparse.py --out data/hard/sparse.json --workers 6
```

```bash
python scripts/data/relabel.py --rule high+agree --hours 15 --clean-hours 12
```

```bash
python scripts/data/relabel.py --rule high+agree --hours 15 --soft-hours 25 --name v6
```

**Validation set with exact answers, and the pitch index** used when vocals and accompaniment are matched by key:

```bash
python scripts/data/soft_set.py
```

```bash
python scripts/data/check_soft.py
```

```bash
python scripts/data/pitch_index.py data/manifests/v6_clean.jsonl data/pitch/v6.npz
```

`musdb.py`, `singers.py`, `relabel.py` and `soft_set.py` write their lists again. They should equal the ones in `repro/lists/` up to rounding of the loudness values; if one does not, restore ours by deleting it and running `install_lists.py` again.

**The two hard lists cannot be recomputed exactly.** `pu_b.json` was mined with an intermediate checkpoint of the previous model, `nvs-p-v4`. That checkpoint chose data only; none of its weights are in `nvs-p-v5`. `ok.json` keeps the passages without a voice: an audio language model listened to one 12 s excerpt per song, and we did not check each by ear. Use the lists as they are.

Check that everything is there:

```bash
python scripts/train/reproduce_v5.py --check
```

## 4. Train

```bash
python scripts/train/reproduce_v5.py
```

An interrupted run continues where it stopped. `--dry-run` prints every command, `--until mean70` stops after a stage.

![Stages of nvs-p-v5](figures/lineage.png)

| Stage | What happens | Steps | Hours |
|---|---|---|---|
| `ab6_new` | From the public model, with the labels of both teachers | 1500 | 0.40 |
| `ab6_dry` | The same plus dry vocals in 25 % of the samples | 1500 | 0.64 |
| `ab6_local` | The same plus a loss relative to the local level of the accompaniment | 1500 | 0.63 |
| `mean70` | public model + 0.7 × mean change of the three | | |
| `e38_adv` | Penalties for lost partials and extra energy, and a discriminator | 1500 | 1.60 |
| `mine_gap` | 2000 of 9577 windows on which the second teacher is at least 2 dB better | | |
| `e43_gap` | Those windows, with the output of the teacher as the answer | 750 | 0.99 |
| `mhh` | `mean70` + half the change of `e38_adv` + half the change of `e43_gap` | | |
| `mine_still`, `plan` | 400 windows without vocals; two passes over all 2400 in a fixed order | | |
| `e45c_dip` | True vocals as the answer, and a loss on the worst 5 % of level errors | 600 | 0.31 |
| `d80c` | `mean70` + 0.8 × change | | |
| `e46c_l0` | 4800 windows made on the fly | 600 | 0.31 |
| `no23c` | `mean70` + change, without layers 2 and 3 | | |
| `e60c` | Only the output heads below 2 kHz; 40 % real songs, answered by the second teacher where both agree | 1200 | 0.65 |

The letter `c` marks stages that were trained again without ShareAlike tracks. The reasons behind each stage are in [experiments.md](experiments.md), the measurements after each stage in [report.md](report.md).

**How close will a rerun be?** Seeds, order of the lists and order of the stored clips are fixed. The weights will still not be equal bit by bit:

- Mixed precision and multi-threaded GPU kernels are not deterministic.
- Our run of `e38_adv` was interrupted once and resumed. Which samples were drawn right after that point is not recorded.
- `finetune.py` falls back to one window at a time when little memory is free. We ran `e43_gap` that way (`--batch 1 --accum 8`), the others with `--batch 2 --accum 4`.

As a rough guide, `e60` and `e60c` are two trainings of the last stages on slightly different data. They differ by 0.005 dB in mean SDR on the validation songs, and by at most 0.03 dB in the listening measures.

The training code here was translated and cleaned up after the release. On random input all losses and the discriminator give bit-identical results to the original, and 49 training windows drawn with the old and the new code were equal in every field. We also ran short trainings of five stages with the same seed, twice with the original scripts and once with the ones here, and compared the weights:

| Stage | Steps | Moved from the start | Original against original | Original against this code |
|---|---|---|---|---|
| `ab6_local` | 8 | 0.160 | 0.0176 | 0.0176 |
| `e38_adv` | 8 | 0.182 | 0.0154 | 0.0154 |
| `e43_gap` | 4 | 0.0079 | 0.00070 | 0.00071 |
| `e45c_dip` | 4 | 0.0078 | 0.00082 | 0.00083 |
| `e60c` | 12 | 0.064 | 0.0037 | 0.0038 |

The numbers are Euclidean distances over all weights of the model (EMA weights where a stage keeps them). The new scripts differ from the original ones by as much as the original ones differ from themselves. This covers the first steps only. We have not repeated the whole recipe with the code in this repository.

## 5. Evaluate

```bash
python scripts/eval/songs.py --models runs/e60c/last.pt --set valid --out results/valid.json
```

```bash
python scripts/eval/sustained_notes.py --set valid --models v5=runs/e60c/last.pt --out results/notes_valid
```

```bash
python scripts/eval/leaked_phrases.py --models start=runs/ab6_soup/mean70.pt v5=runs/e60c/last.pt --out results/leaked.json
```

Expected on the 14 validation songs for `e60c`: vocal SDR 11.630 dB, 295 leaked half seconds. The other values are in `repro/results/`. Look at more than SDR: missing accompaniment, false removal and leaked phrases catch what SDR hides, and listen to the clips of `scripts/eval/accompaniment.py --clips`. Use `--set test` once, at the very end.

All figures of the report are drawn from `repro/results/`, no GPU needed:

```bash
python repro/figures/quality.py && python repro/figures/method.py && python repro/figures/system.py && python repro/figures/stages.py
```

## 6. Export

```bash
python scripts/export/ultra_graph.py --ckpt runs/e60c/last.pt --frames 768 --save build/v5/deploy_768.pt
```

```bash
python scripts/export/ultra_pte.py --model build/v5/deploy_768.pt --out export/nvs-p-v5.pte --int8 --fuse --fold-gain --rows-time 2 --rows-band 32 --early-bands 2 --slab-half 2 --slab-quarter 2
```

The last options split large matrix products and merge layers. The result is mathematically the same and needs less memory and time. We exported with ExecuTorch 1.6.0; the app runs the file with ExecuTorch 1.5.1. NPU weights: [npu/README.md](../npu/README.md). CPU runtime with the faster packing step: [cpu/README.md](../cpu/README.md).

## Standard tier

The small model is trained from scratch on FMA only, about 17 hours. After 210,000 steps there is little left to gain.

```bash
python scripts/train/standard.py --run m_v1 --tier M --manifest data/manifests/fma_full.jsonl --steps 290000 --batch 8 --lr 4e-4 --warmup 2000 --weight-decay 0.01 --grad-clip 5 --ema 0.9995 --stft-weight 10 --amp --workers 12 --p-remix 0.5
```

```bash
python scripts/export/standard_pte.py --ckpt runs/m_v1/best.pt --out export/nvs-m-v1.pte
```

## The previous Ultra model, `nvs-p-v4`

```bash
python scripts/train/ultra.py --run pu_a --manifest data/manifests/fma_full.jsonl data/manifests/musdb_train.jsonl --steps 3000 --muon 1e-4 --real-weight 25 --clean-inst 1 --remix 0.6 --shifted 0.3
```

```bash
python scripts/train/ultra.py --run pu_b --init runs/pu_a/last.pt --manifest data/manifests/fma_full.jsonl data/manifests/musdb_train.jsonl --silence 0.05 --no-vocals 0.2 --real-weight 25 --clean-inst 1 --remix 0.6 --shifted 0.3 --steps 2000 --lr 5e-6 --muon 5e-5 --warmup 100 --ema 0.998 --seed 1
```

```bash
python scripts/train/ultra.py --run pu_c --init runs/pu_b/last.pt --manifest data/manifests/fma_full.jsonl data/manifests/musdb_train.jsonl --silence 0.1 --hard data/hard/pu_b.json --p-hard 0.3 --hard-db -25 --no-vocals 0.2 --real-weight 25 --clean-inst 1 --remix 0.6 --shifted 0.3 --steps 2000 --lr 5e-6 --muon 5e-5 --warmup 100 --ema 0.998 --seed 2
```

```bash
python scripts/train/mix.py --new runs/pu_c/best.pt --share 0.5 --out runs/pu_c/soup
```

The command of `pu_a` was put together from the notebook; its seed and some defaults were not recorded. This model did use FMA tracks under CC BY-SA, so do not mix its weights with the ones above.

## Conventions on the phone

- Input is 44.1 kHz stereo. Other rates are resampled first; the vocals are converted back and subtracted from the original samples.
- Every window is brought to a fixed loudness before the network, and the output is divided by the same factor.
- Spectrum layout `[1, 4, bins, frames]`; the four channels are left real, right real, left imaginary, right imaginary. The highest bin is left out.
- Standard: 4096-point transform, hop 1024, 256 frames. Ultra: 2048 points, hop 441, 768 frames.
- Neighbouring windows overlap by 6 % with a cross-fade.
