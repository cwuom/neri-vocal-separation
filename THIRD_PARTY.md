# Third-party code, models and data

## Code included in the repository

| What | Source | License |
|---|---|---|
| `third_party/musetric/` | [musetric/lab](https://github.com/musetric/lab), Copyright (c) 2020-2026 Vladlen Popelenkov, derived from [lucidrains/BS-RoFormer](https://github.com/lucidrains/BS-RoFormer) | MIT, see `LICENSE` in that directory |
| `npu/htp-idle-clocks.patch`, `npu/patch-htp.py`, `npu/fa-resident*.inc` | changes to the ggml Hexagon backend in [llama.cpp](https://github.com/ggml-org/llama.cpp) | original code MIT |
| `cpu/patch-xnnpack.py`, `cpu/fast_pack*.h` | changes to [XNNPACK](https://github.com/google/XNNPACK) as shipped with [ExecuTorch](https://github.com/pytorch/executorch); the packing step replaces one of [KleidiAI](https://gitlab.arm.com/kleidi/kleidiai) and writes the same layout | original code BSD-3-Clause (XNNPACK, ExecuTorch), Apache-2.0 and BSD-3-Clause (KleidiAI) |

## Not included, download yourself

| What | Used for | License |
|---|---|---|
| [musetric/mel-band-roformer-duality-student](https://huggingface.co/musetric/mel-band-roformer-duality-student) | starting point of the Ultra tier | Apache-2.0, full text in `third_party/Apache-2.0.txt` |
| [Aname-Tommy/Mel-Band-Roformer_Duality](https://huggingface.co/Aname-Tommy/Mel-Band-Roformer_Duality) | first teacher | Apache-2.0 |
| BS-RoFormer Viperx 1297 | second teacher | no per-file license statement, training data not published; judge for yourself |
| [ZFTurbo/Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training) | three of its model files are needed to run the teachers | MIT |
| [FMA](https://github.com/mdeff/fma) | training audio | per song. `scripts/data/select_fma.py` keeps only CC0, public domain, CC BY, CC BY-SA; when releasing weights, build the attribution table with `scripts/data/credits.py` |
| [MUSDB18-HQ](https://doi.org/10.5281/zenodo.3338373) | fine-tuning and evaluation | educational and non-commercial use only |
| [GTSinger](https://github.com/AaronZ345/GTSinger), [M4Singer](https://github.com/M4Singer/M4Singer) | dry vocals | CC BY-NC-SA 4.0 |
| Hexagon SDK | building the NPU libraries | Qualcomm's terms, you must accept them yourself |

## Trained weights

- FMA only: attribute the tracks used.
- With MUSDB18-HQ: non-commercial use only, and the release must say so. `nvs-p-v4` is this kind.
- With GTSinger or M4Singer: release the weights under CC BY-NC-SA 4.0; then use no FMA tracks with "share-alike" terms (`--no-sa`), and do not mix with the weights above. `nvs-p-v5` is this kind: 8,014 FMA tracks under CC0, public domain or CC BY, MUSDB18-HQ, GTSinger and M4Singer. The track list with authors is in the release.

The teachers' own training data is not fully published, so the licensing of the whole chain cannot be called clean.
