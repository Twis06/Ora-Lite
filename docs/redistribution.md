# Redistribution review

Reviewed 2026-12-17. This inventory records the source revisions and license declarations found for this research preview. It is a scope review, not a legal opinion. An upstream code or model license alone does not resolve rights to third-party images, examples or derived packages.

## Material in the alpha

Original MLX inference, conversion, benchmark and adaptation code, nominal camera parameters, laptop durations, sorted scalar timings and errors, aggregate counts, tests, documentation, original drawn animation and synthesized audio. The film contains no reference frames, licensed demonstration clips, downloaded music or font files. Original code uses the [Apache-2.0](../LICENSE) license with [upstream attribution](../NOTICE).

## Laptop dependencies

The [Ora code](https://github.com/amazon-far/Ora/tree/a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da) is fetched into a user cache. The preparation script verifies the pinned Git revision and checks the hashes of eleven [Ora-BF16 sidecars](https://huggingface.co/Amazon-FAR/Ora-BF16/tree/88b958391af7f29bcbbd166727d104d45391b713), including the tokenizer, normalization statistics and action decoder. The converter checks the official checkpoint digest before converting. The public tree contains filenames and digests. It excludes all of these downloads and converted tensors. [MLX](https://github.com/ml-explore/mlx) and [MLX LM](https://github.com/ml-explore/mlx-lm) are separately installed dependencies. Their license terms apply to their respective distributions.

## Sources inspected

| Pinned source | Repository or card declaration | Treatment |
| --- | --- | --- |
| [amazon-far/Ora · a5a61e684](https://github.com/amazon-far/Ora/tree/a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da) | Apache-2.0 | Reference camera geometry and teacher project. Nominal constants documented in source. |
| [amazon-far/Ora-FP8 · cc37182a6](https://huggingface.co/amazon-far/Ora-FP8/tree/cc37182a6e944782cbc5cf7ae8285c9306c48510) | Apache-2.0 | Teacher source. The archived targets came from a quantized teacher. Checkpoint and targets excluded. |
| [ora-omni/ora-omni.github.io · 32419e445](https://github.com/ora-omni/ora-omni.github.io/tree/32419e445e60086803f755628fd5ab033fa4a270) | No license identified | Demonstration site. Footage, frame crops and derived sample packs withheld. |
| [allenai/MolmoAct2-BimanualYAM-Dataset · e9f21ae15](https://huggingface.co/datasets/allenai/MolmoAct2-BimanualYAM-Dataset/tree/e9f21ae15074330839f2ac25ed4b49d76dfa1f9c) | Apache-2.0 | Auxiliary bimanual data. No clips, labels or fitted banks shipped. |
| [sahilchat/srplb-wam-sim-demos · 0bda8f135](https://huggingface.co/datasets/sahilchat/srplb-wam-sim-demos/tree/0bda8f1355c354ccd838f8cdfb1a6c49feb14822) | MIT | Auxiliary simulated demos. No clips or labels shipped. |
| [RoboColosseum/RoboColosseum-25K · 92ce78c1e](https://huggingface.co/datasets/RoboColosseum/RoboColosseum-25K/tree/92ce78c1e34068547a8a7759736671081373316b) | Apache-2.0 | External evaluation source. No files shipped. |
| [JayCao99/xarm-hang-blue-mug-v0 · 545697d51](https://huggingface.co/datasets/JayCao99/xarm-hang-blue-mug-v0/tree/545697d5113a908d331c99f012353389c4d0fe9e) | No license identified | External blue-mug candidate. No files shipped. |
| [TorchVision models](https://docs.pytorch.org/vision/stable/models.html) | Terms can vary by weight set | The private runtime includes resnet18-f37072fd.pth. This release ships no pretrained vision weights. |

The [Ora checkpoint listing](https://github.com/amazon-far/Ora#checkpoints) and FP8 model card identify Apache-2.0. For redistribution of covered material, follow [section 4](https://www.apache.org/licenses/LICENSE-2.0#redistribution), include the license, mark modifications and preserve applicable copyright and NOTICE references. See the [upstream third-party inventory](https://github.com/amazon-far/Ora/tree/a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da/THIRD_PARTY_LICENSES). The release omits their model, bundled assets and serving code. MIT-covered copies require preservation of their copyright and permission notice.

## Unresolved material

The private replay and runtime combine demonstration frames, cached actions, a pretrained image backbone and demonstration-specific fitted parameters. No affirmative grant for the gallery media was located in the reviewed revision. Public visibility alone is insufficient evidence of permission to republish. See [GitHub licensing guidance](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository). A missing card license means unresolved terms. It is not a finding of infringement.

For a future weights release, separate the student-only tensors from observation examples and image checkpoints, trace training inputs to their licenses, and resolve the gallery permissions or replace those inputs with cleared demonstrations. Review the resulting student independently. This candidate includes no weight URL, source recording, frame array, teacher action vector or cloud credential.

## Film credits

Original animation, illustration and sound for Ora-Lite. Typography uses [Fraunces](https://github.com/google/fonts/tree/main/ofl/fraunces), [DM Sans](https://github.com/google/fonts/tree/main/ofl/dmsans) and [DM Mono](https://github.com/google/fonts/tree/main/ofl/dmmono) from Google Fonts, each supplied with SIL OFL 1.1. The typeset output is rendered into the film.
