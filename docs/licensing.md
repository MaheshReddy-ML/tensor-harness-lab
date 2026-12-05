# Licensing and redistribution

Original framework code, examples and documentation are licensed under [Apache License 2.0](../LICENSE). Model snapshots, research datasets, original third-party artifacts and their licenses are separate. The wheel contains framework code and its license. It contains no bundled datasets, cached checkpoints, pretrained weights, or upstream code.

| Component | Terms and handling |
| --- | --- |
| NumPy | BSD-3-Clause. Installed as a dependency. [Upstream license](https://numpy.org/doc/stable/license.html) |
| Apple MLX and MLX-LM | MIT. Optional installed dependencies. [MLX](https://github.com/ml-explore/mlx/blob/main/LICENSE) and [MLX-LM](https://github.com/ml-explore/mlx-lm/blob/main/LICENSE) |
| Transformers, Tokenizers, Safetensors and Hugging Face Hub | Transitive MLX ecosystem dependencies. Apache-2.0 notices remain with their installations. [Transformers](https://github.com/huggingface/transformers/blob/main/LICENSE) · [Tokenizers](https://github.com/huggingface/tokenizers/blob/main/LICENSE) · [Safetensors](https://github.com/safetensors/safetensors/blob/main/LICENSE) · [Hub](https://github.com/huggingface/huggingface_hub/blob/main/LICENSE) |
| pytest and setuptools | MIT. Test and build dependencies. [pytest](https://github.com/pytest-dev/pytest/blob/main/LICENSE) · [setuptools](https://github.com/pypa/setuptools/blob/main/LICENSE) |
| Qwen2.5-1.5B-Instruct and Qwen3-4B MLX 4-bit | The listed snapshots carry Apache-2.0. Use matching model-card, license and attribution obligations for any independent distribution of original or modified weights. [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · [Qwen3 conversion](https://huggingface.co/mlx-community/Qwen3-4B-4bit) |
| Qwen2.5-0.5B-Instruct and Qwen3-1.7B | Apache-2.0 upstream. The harness study uses BF16 and MLX 4-bit snapshots respectively. The release carries no weights. [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [Qwen3](https://huggingface.co/Qwen/Qwen3-1.7B) |
| HotpotQA | CC BY-SA 4.0. The research uses attributed local data. The release benchmarks generate new synthetic items. [Dataset license](https://hotpotqa.github.io/) |
| MIT experiment, CounterFact, IMDb, PIQA, OfficeQA and related research inputs | The framework references the local research records by path. Data copies, pretrained artifacts and upstream source code are excluded from the package. |

The project directory and Python distribution use **Tensor Harness Lab**. The Python distribution name returned HTTP 404 from the PyPI metadata endpoint at release preparation. The distribution is provided through GitHub Releases. Public datasets, upstream source and model snapshots remain subject to their own terms.
