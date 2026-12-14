<p align="center">
  <img src="assets/weaver-card.png" alt="Weaver: 2.4× faster than llama.cpp at 32k context" width="100%">
</p>

# Weaver

Run mixture-of-experts models that are bigger than your RAM and VRAM. Weaver keeps the
experts a model actually uses in VRAM, streams the rest from your SSD, and hides the
streaming behind the compute. A 35B model runs on an 8 GB laptop GPU at 24 tok/s
from a cold start and 50 once its expert cache is warm, and at 20 tok/s with 98k
tokens in context.

Rust + CUDA, zero dependencies, Linux.

## Install

```sh
curl -fsSL https://raw.githubusercontent.com/trowel344/weaver/master/install.sh | sh
weaver pull Qwen/Qwen3.5-4B     # any safetensors model on Hugging Face
weaver                          # pick the model, start chatting
```

No `curl`? `wget -qO- https://raw.githubusercontent.com/trowel344/weaver/master/install.sh | sh`
does the same. The installer picks the GPU build for NVIDIA RTX 20-series, GTX 16-series and newer, the CPU build
otherwise. It needs only the NVIDIA driver, not the CUDA toolkit.
[More install options](docs/USAGE.md#install)

## Against llama.cpp

Same laptop (RTX 4060 8 GB, 15 GB RAM), same 35B model, both at 4 bits:

| context | llama.cpp | Weaver | |
|---|---|---|---|
| short prompt, cold start | **27.5 tok/s** | 24.4 tok/s | llama.cpp 13% ahead |
| short prompt, warmed up | 27.5 tok/s | **51.7 tok/s** | **1.9×** |
| 32k | 11.7 tok/s | **28.3 tok/s** | **2.4×** |
| 98k | 8.3 tok/s | **19.9 tok/s** | **2.4×** |

Weaver's first replies are its slowest: the expert cache starts empty and is warm after
a few hundred tokens, or after any long prompt. llama.cpp's numbers are after its own
warm-up pass.
[How it was measured](docs/BENCHMARKS.md)

## Use it

```sh
weaver                                   # pick a model, then chat
weaver qwen 4b                           # start a model by any part of its name
weaver models                            # the models you have
weaver update                            # update weaver (--check only looks)
weaver --prompt "Why is the sky blue?"   # one answer, then exit
weaver serve                             # chat in your browser at localhost:8080, plus OpenAI and Ollama APIs
weaver pull <org/name>                   # download (and pack) a model
weaver pull <org/name>-GGUF:Q4_K_M       # or one file of a GGUF repo
weaver import model.gguf                 # use a GGUF you already have
weaver import llama3.2:3b                # or a model from Ollama's store
weaver inspect <model>                   # show a model's architecture
weaver doctor                            # GPU, driver, memory, disks: what will run
```

Long context: `--ctx 32768`. Spare RAM is used as an expert cache, always leaving 3 GiB
free; `WEAVER_RAM_GIB=0` turns that off. If the computer still runs low on memory, weaver
stops itself with a message rather than letting the system freeze.
[All commands and settings](docs/USAGE.md)

## Requirements

- Linux x86_64 with AVX2.
- An NVIDIA GPU, RTX 20-series / GTX 16-series or newer, for speed. Two GPUs work too. 2 GB of free VRAM is enough for a 35B
  mixture of experts (17 tok/s); more VRAM is faster. The CPU build runs everything: the
  same 35B at about 9 tok/s on a 16 GB laptop with no GPU.
- An NVMe SSD for models bigger than memory.

Built and measured on an RTX 4060 Laptop (8 GB), 15 GB RAM, NVMe.

## Build from source

```sh
git clone https://github.com/trowel344/weaver && cd weaver
cargo build --release --offline    # without nvcc it builds the CPU version
```

## Docs

- [Usage](docs/USAGE.md): every command, the chat screen, all settings, packing models.
- [Benchmarks](docs/BENCHMARKS.md): the llama.cpp comparison, models that run, the gates.
- [How it works](docs/HOW-IT-WORKS.md): the pager, the 4-bit format, the design rules.
- [DESIGN.md](DESIGN.md) and [GOALS.md](GOALS.md): every measurement, including the ideas that lost.

## Contributing

Bug reports and measured improvements are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).
Questions go to [Discussions](https://github.com/trowel344/weaver/discussions), security
issues to [SECURITY.md](SECURITY.md).

## License

Apache-2.0
