# EchoCUA

<h3 align="center">
  Accelerating Computer-Use Agents with Lossless Speculation on Tokens and Screenshots
</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2612.47105"><b>Paper</b></a> ·
  <a href="https://huggingface.co/HideOnBush/EchoCUA"><b>GRU Weights</b></a> ·
  <a href="#quick-start"><b>Quick Start</b></a> ·
  <a href="#osworld-with-the-official-agents"><b>OSWorld</b></a> ·
  <a href="#using-your-own-model"><b>Training</b></a> ·
  <a href="#citation"><b>Citation</b></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.47105"><img alt="arXiv 2612.47105" src="https://img.shields.io/badge/arXiv-2612.47105-B31B1B.svg"></a>
  <a href="https://huggingface.co/HideOnBush/EchoCUA"><img alt="GRU weights on Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-GRU%20weights-FFD21E.svg"></a>
  <a href="pyproject.toml"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg"></a>
  <a href="configs/"><img alt="vLLM 0.19.0" src="https://img.shields.io/badge/vLLM-0.19.0-147D64.svg"></a>
  <a href="LICENSE"><img alt="Apache 2.0 license" src="https://img.shields.io/badge/License-Apache%202.0-blue.svg"></a>
</p>

**EchoCUA** speeds up computer-use agents by starting inference while the screen updates and verifying
multiple candidate tokens in one model pass. Across OSWorld and MobileWorld, the
[paper](https://arxiv.org/pdf/2612.47105) reports **1.55–3.09× decoding speedups** and
**39.7–53.8% shorter end-to-end task times** relative to autoregressive decoding.

<p align="center">
  <a href="assets/pipeline.png"><img src="assets/pipeline.png" width="100%" alt="EchoCUA pipeline. EchoWait starts inference on candidate screenshots and recycles cancelled output. EchoTree combines retrieved and GRU-generated drafts for verification by the target model."></a>
</p>

- **[EchoWait](echowait/) · Between calls.** While the GUI updates, EchoWait prefills the shared prompt
  prefix and starts inference on candidate screenshots. It keeps a trial only if its prompt matches the
  released prompt exactly. Tokens from cancelled trials become drafts for the next call.
- **[EchoTree](echotree/drafter/) · Within a call.** EchoTree retrieves text from earlier responses in
  the same task and combines it with predictions from a small GRU trained on other tasks. The target model
  verifies the resulting 15-node tree in one forward pass.

This release includes the [vLLM server](echotree/server/), [OSWorld adapters](echowait/osworld/),
[trained drafters](assets/README.md), and [training code](echotree/train/) for the models below.
The [paper](https://arxiv.org/abs/2612.47105) covers additional models and benchmarks.

## Supported models

| Model | Hugging Face checkpoint | Server configuration |
|---|---|---|
| OpenCUA-7B | [xlangai/OpenCUA-7B](https://huggingface.co/xlangai/OpenCUA-7B) | [OpenCUA config](configs/server-opencua-7b.yaml) |
| GUI-Owl-7B | [mPLUG/GUI-Owl-7B-Desktop-RL](https://huggingface.co/mPLUG/GUI-Owl-7B-Desktop-RL) | [GUI-Owl config](configs/server-gui-owl-7b.yaml) |

Both models run on a single NVIDIA GPU with at least 24 GB of memory.

## Installation

EchoTree runs inside vLLM 0.19.0 and needs a CUDA GPU. Python 3.10 or newer (developed and tested with 3.12).

```bash
git clone https://github.com/Edward-JianQAQ/Echo_CUA.git
cd Echo_CUA
pip install -e ".[server]"                  # the EchoTree server, on the GPU machine
python scripts/download_weights.py          # the trained GRU drafters (2 x 325 MB)
```

The EchoWait client is a separate, light install for the agent's environment, and the training code needs
neither vLLM nor a GPU:

```bash
pip install -e ".[echowait]"                # EchoWait: numpy, pillow, httpx (and openai for the GUI-Owl adapter)
pip install -e ".[train]"                   # building the drafter files for another model
```

## Quick Start

Start the server:

```bash
python -m echotree.server --config configs/server-opencua-7b.yaml --port 8000
```

It serves OpenAI chat completions (non-streaming) at `http://127.0.0.1:8000/v1`. On a 24 GB GPU add
`--engine kv_cache_memory_bytes=4294967296`. The first start compiles the verification kernels; later starts
reuse them from `~/.cache/echocua`.

Send requests with an OpenAI-compatible client. Add the header `X-EchoTree-Episode` with one id per task run,
so that EchoTree can draft from the earlier responses of the same task:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
response = client.chat.completions.create(
    model="opencua-7b", messages=messages, max_tokens=2048, temperature=0,
    extra_headers={"X-EchoTree-Episode": "task-0001-run-1"})
print(response.choices[0].message.content)
print(response.model_extra["echotree"])      # verification passes and engine seconds of this call
```

`examples/quickstart.py` is a complete script. EchoTree drafts for plain greedy requests (`temperature=0`,
without penalties or output constraints); with `--sampled-verification` it also drafts for sampling requests.
Any other request that the server accepts is decoded by vLLM as usual.

**Output fidelity.** EchoTree is lossless by design. Run-time non-determinism of GPU serving (for example, a floating-point
reduction order that changes with kernel compilation across server starts) can still flip near-tied token
choices, so even two autoregressive runs on identical prompts can diverge. The paper measures EchoTree against
this run-to-run variation.

### Several agents on one server

```bash
python -m echotree.server --config configs/server-opencua-7b.yaml --port 8000 --max-num-seqs 4
```

Up to `--max-num-seqs` requests share each forward pass, each with its own draft.

### Server options

| Option | Meaning |
|---|---|
| `--config FILE` | Server configuration (model, engine arguments, drafter configuration). |
| `--host`, `--port`, `--uds` | Where to listen (default `127.0.0.1:8000`; `--uds PATH` listens on a Unix socket instead, or on both when `--port` is given too). |
| `--api-key KEY` | Require `Authorization: Bearer KEY` (default `$ECHOTREE_API_KEY`). |
| `--gpu N` | GPU to use. |
| `--model PATH_OR_ID` | Model location, overriding the configuration. |
| `--max-num-seqs B` | Requests verified together per pass. |
| `--engine KEY=JSON` | Add or replace one vLLM engine argument. |
| `--sampled-verification` | Draft and verify sampling requests as well. |
| `--cache-dir DIR` | Where compiled kernels are kept across starts. |
| `--log-dir DIR` | Write one JSON line per call to `DIR/calls.jsonl`. |

Besides the OpenAI endpoints the server has `GET /health`, `GET /v1/echotree/state`, `POST /v1/echotree/cancel`
and `POST /v1/echotree/forget` (see EchoWait below), and `POST /v1/echotree/reset` (forget every episode and
clear the caches).

## EchoWait

EchoWait runs in the agent loop. Its mechanisms can be used separately: adaptive visual stabilization needs no
server; context prefill and speculative trials talk to the EchoTree server.

### OSWorld with the official agents

`examples/run_osworld.py` runs OSWorld tasks with the official OpenCUA or GUI-Owl agent on an EchoTree server.
The agent classes are the official ones, with their own prompts and parsing; EchoWait hooks into the
environment's `step` and into the agent's model call.

```bash
git clone https://github.com/xlang-ai/OSWorld.git      # set up its environment and a VM provider as its README says
python -m echotree.server --config configs/server-opencua-7b.yaml --port 8000 &
# once the server has printed "EchoTree server ready":
python examples/run_osworld.py --osworld-root OSWorld --model opencua-7b --server http://127.0.0.1:8000 \
    --provider docker --task-file examples/osworld-100.json --domain chrome --result-dir results
```

`examples/osworld-100.json` lists the paper's OSWorld-100 evaluation tasks; `--domain chrome` runs its Chrome
tasks, and without `--domain` all 100 run. Results are written in the layout of OSWorld's own runners, so its
`show_result.py` reads them. Every task folder also gets `echowait.jsonl`, one line per EchoWait event
(captures, releases, prefills, trials). `--no-prefill` and `--no-speculative` switch context prefill and
speculative trials off; `--model gui-owl-7b` runs the GUI-Owl agent against `configs/server-gui-owl-7b.yaml`.
The adapters were tested with [OSWorld at `b138d34`](https://github.com/xlang-ai/OSWorld/tree/b138d34).
The GUI-Owl adapter sets the repetition penalty to 1.0 to enable drafting.

Use a separate `--result-dir` for each configuration. The runner skips tasks with an existing `result.txt`
and reports the average only for scores collected in the current invocation.

### Your own agent loop

```python
import time
from echowait import EarlyInference, PolicyClient, Stabilizer, new_episode_id, prefill_body

client = PolicyClient("http://127.0.0.1:8000")
stabilizer = Stabilizer()                           # desktop preset: 0.5 s polls, 2,000-pixel rule, 9 s timeout
early = EarlyInference(client, new_episode_id())    # one per task run

# after the model's response is parsed: prefill what is already known of the next prompt
early.prefill(prefill_body(build_request(history, screenshot=b"")))
execute(action)
action_end = time.monotonic()
# every captured screenshot starts a trial; the screenshot that settles is released
frame, reason, frames = stabilizer.wait_for_stable(
    take_screenshot, action_end,
    on_capture=lambda captured, purpose: early.candidate(build_request(history, captured.image), captured.index))
# the response for the released screenshot: the kept trial, or a direct call
status, response, info = early.reply(build_request(history, frame.image))
...
early.close()                                       # when the task ends
```

`build_request` stands for your agent's function that builds the chat-completions request for a screenshot. A
trial is kept only when its request equals the request for the released screenshot. `StabilizerConfig` holds
the polling intervals, the pixel rule, the ignored screen regions and the timeout; its default is the desktop
preset used on OSWorld (1920×1080).

The server side of the protocol is two headers and two calls. `X-EchoTree-Episode: <id>` names the task run.
`X-EchoTree-Speculative: <token>` marks a request as a trial, and `POST /v1/echotree/cancel` with
`{"speculative": "<token>"}` withdraws it: a trial cancelled while it runs answers
`{"cancelled": true, "kept_tokens": n}`, and its tokens are recycled as drafts for the next request of the
episode. `POST /v1/echotree/forget` with `{"episode": "<id>"}` drops an episode's history when its task run
ends.

## Using your own model

The acceptance rates and the GRU drafter are built offline from the model's own trajectories: the responses it
produced while running tasks. For a benchmark evaluation, build them from tasks that are disjoint from the
evaluated ones.

```bash
# trajectories.jsonl holds one line per model call:
#   {"task": "<task id>", "step": 1, "response": "<the model's full response text>"}
python -m echotree.train acceptance --trajectories trajectories.jsonl --tokenizer <model> \
    --stop-token-id <id> --append-stop-token --out out/
python -m echotree.train gru --trajectories trajectories.jsonl --tokenizer <model> \
    --stop-token-id <id> --append-stop-token --val-fraction 0.15 --device cuda --out out/
python -m echotree.train config --acceptance out/acceptance-rates.npz --gru out/gru-drafter.pt \
    --shortlist out/shortlist.json --base configs/drafter-opencua-7b.yaml --model <model> \
    --out configs/drafter-my-model.yaml
```

`acceptance` builds the intra-task acceptance rates and takes a few minutes on a CPU. `gru` trains the GRU
drafter with the paper's recipe and takes under an hour on one GPU or on a CPU for a 7B model's trajectories.
`--stop-token-id` is the token id that ends a response of the model (151644 for OpenCUA-7B, 151645 for
GUI-Owl-7B), and `--append-stop-token` appends it to every response text. `config` writes a drafter
configuration for the new files. Point a copy of a server configuration at it (`model` and its `revision`,
`served_model_name`, `drafter_config`) and start the server.

The vLLM integration targets the Qwen2.5-VL model family that the supported models build on. EchoTree also runs
without a GRU drafter: `config` without `--gru` and `--shortlist` writes a configuration that drafts from
intra-task history only.

## Tests

```bash
pip install -e ".[server,echowait,train,test]"
pytest
```

The tests run on a CPU. With `OSWORLD_ROOT` set to an OSWorld checkout, the adapter tests also run the official
agent classes and run loops.

## Citation

```bibtex
@article{jian2026echocua,
  title   = {EchoCUA: Accelerating Computer-Use Agents with Lossless Speculation on Tokens and Screenshots},
  author  = {Jian, Xiangru and Wu, Zhiang and Gu, Lingwei and Pang, Wei and Lin, Jimmy and Zhang, Hong},
  journal = {arXiv preprint arXiv:2612.47105},
  year    = {2026}
}
```

## Repository layout

| Path | What |
|---|---|
| `echotree/drafter/` | Draft construction: intra-task retrieval, the GRU drafter, the hybrid speculation tree. |
| `echotree/vllm/` | vLLM 0.19 integration: tree attention, single-pass tree verification, KV-cache compaction. |
| `echotree/server/` | OpenAI-compatible server, with the trial protocol EchoWait uses. |
| `echotree/train/` | Builds the acceptance rates and trains the GRU drafter from a model's own trajectories. |
| `echowait/` | Adaptive visual stabilization, context prefill, speculative early inference; OSWorld adapters. |
| `configs/` | Server and drafter configurations of the supported models. |
| `assets/` | Trained drafter files (see `assets/README.md`). |
| `examples/` | A quick-start client and an OSWorld runner. |
| `tests/` | Unit tests (CPU only). |

## License and acknowledgements

Apache License 2.0 (see `LICENSE`). EchoTree builds on [vLLM](https://github.com/vllm-project/vllm); the OSWorld
adapters drive the official agents of [OSWorld](https://github.com/xlang-ai/OSWorld),
[OpenCUA](https://github.com/xlang-ai/OpenCUA) and [GUI-Owl](https://github.com/X-PLUG/MobileAgent).
