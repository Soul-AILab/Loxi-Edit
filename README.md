<div align="center">

# Loxi-Edit: Real-Time Reference-Guided<br>Character Replacement for Live Video Streams

Dingcheng Zhen&#42;<sup>✉</sup> · Qian Qiao&&#42; · Bo Hu&&#42; · Tan Yu&#42; · Xinsheng Wang<sup>✉</sup>

\* Equal contribution. &nbsp; <sup>✉</sup> Corresponding authors.

**V1.0 Preview · December 2026**

<a href="https://arxiv.org/abs/2612.12697"><img src="https://img.shields.io/badge/Technical-Report-red" alt="Technical Report"></a>
<a href="https://soul-ailab.github.io/loxi-edit/"><img src="https://img.shields.io/badge/Project-Page-green" alt="Project Page"></a>
<a href="https://github.com/Soul-AILab/Loxi-Edit"><img src="https://img.shields.io/badge/GitHub-Code-blue" alt="Code"></a>
<a href="https://huggingface.co/Soul-AILab/Loxi-Edit"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow" alt="Model Weights"></a>

**Character replacement · Streaming video editing · Autoregressive video diffusion**

</div>

**Loxi-Edit** is a **1.3B, four-step autoregressive diffusion model** for real-time, reference-guided character replacement. It replaces the performer in a live video stream with a character from a single reference image—whether a realistic person, an anime character, or an animal—while preserving the performer's motion, expressions, and scene.

This repository provides a file-based inference entry point and a browser demo for **Loxi-Edit**.

<div align="center">
  <video controls playsinline width="960" src="https://github.com/user-attachments/assets/e00db5de-5c59-4112-843a-6a8eb3bf36a3"></video>
</div>

<!-- [Watch the Loxi-Edit showcase](assets/Loxi-Edit_Promo_720p_v2.mp4). -->

## ✨ Highlights

- **Real-time character replacement:** Loxi-Edit sustains **41 FPS at 480×832 on four RTX PRO 6000 GPUs**, exceeding a 24 FPS input stream's frame rate while maintaining a **mean steady-state latency of 397 ms per frame** for live performance and interactive applications.
- **High-quality, temporally consistent results:** Loxi-Edit preserves the driving performance and scene while maintaining the reference character's appearance over time. It achieves the highest MLLM-Scores among evaluated methods on both short- and long-video benchmarks (**4.397 / 4.372 out of 5**, 100 cases each), outperforming runner-up XMax by **0.097 / 0.167**. In a blind study on 30 selected clips, it receives a **64.4% first-choice share among three streaming methods**.
- **Efficient autoregressive diffusion:** a **1.3B, four-step model** combines **Dual-Stream Asymmetric Attention** for motion conditioning with **Stage-Local Forcing** to reuse cleaner local history and **Cross-Timestep Fine-Tuning** to learn this dependency before distillation, supported by a progressive synthetic data pipeline.

Visit the [project page](https://soul-ailab.github.io/loxi-edit/) for visual examples.

## ▶️ Quick Start

Run the following commands from the repository root. Replace `MODEL_PATH` with your checkpoint directory.

### 1. Prepare the environment

#### Step 1: Install Basic Dependencies

Use a CUDA-enabled environment. The base [`requirements.txt`](requirements.txt) is copied from SoulX-LiveAct.

```bash
conda create -n loxiedit python=3.10
conda activate loxiedit
pip install -r requirements.txt
conda install -c conda-forge sox ffmpeg openssl -y
```

#### Step 2: Install SageAttention

Install SageAttention to enable FP8 attention kernels:

```bash
git clone https://github.com/thu-ml/SageAttention.git
cd SageAttention
git checkout v2.2.0
python setup.py install
```

#### Step 3: Install vLLM

Install vLLM for the FP8 GEMM path used when `--mxfp8` is omitted:

```bash
pip install vllm==0.11.0
```

The inference example below additionally requires `lightx2v_kernel` for `--mxfp8`. Install a build compatible with your GPU and CUDA/PyTorch environment that exposes `cutlass_scaled_mxfp8_mm` and `scaled_mxfp8_quant` in `lightx2v_kernel.gemm`; the LightVAE installation above does not replace this requirement.

For the Web Demo, also install `demo/requirements.txt` as shown in the [Web Demo](#-web-demo) section. FFmpeg must include `libx264` support; OpenSSL is used to generate a self-signed HTTPS certificate when needed.

### 2. Download checkpoints

| Resource | Download |
| --- | --- |
| Loxi-Edit checkpoint repository | [🤗 Soul-AILab/Loxi-Edit](https://huggingface.co/Soul-AILab/Loxi-Edit) |

The inference entry point expects this directory layout:

```text
MODEL_PATH/
├── high_noise_model/
│   ├── config.json
│   └── diffusion_pytorch_model.safetensors
├── low_noise_model/
│   ├── config.json
│   └── diffusion_pytorch_model.safetensors
└── Wan2.1_VAE.pth
```

Keep `replace.npz` in the repository root. The script loads its precomputed `context` tensor using a relative path.

### 3. Run inference

```bash
python eval_loxi_edit.py \
  --height 832 --width 480 \
  --ckpt_dir MODEL_PATH \
  --video assets/dance.mp4 \
  --image assets/girl_half.png \
  --output output.mp4 \
  --mxfp8 --fuse_qkv \
  --once
```

`--video` is the **driving video**, and `--image` is the **reference character image**. `--once` generates one result and exits; without it, the script repeats inference and writes to the same output path.

The output contains the driving video on the **left** and the generated video on the **right**, using the input video's FPS. With `--height 832 --width 480`, each panel is 480×832 and the combined output is 960×832. 

For a short validation run, add `--max-chunks 8`. Add `--dura_print` to print per-chunk encoding, denoising, and decoding times. The first run includes compilation and kernel warm-up; consider this when inspecting timings.

### Command-line arguments

The table follows [`eval_loxi_edit.py`](eval_loxi_edit.py). Although the parser defaults some paths to `None`, supply all four paths for the documented command.

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `--ckpt_dir` | `str` | `None` | Checkpoint directory containing both noise models and `Wan2.1_VAE.pth`. |
| `--video` | `str` | `None` | Driving video path. |
| `--image` | `str` | `None` | Reference character image path. |
| `--output` | `str` | `None` | Output MP4 path. Supply an explicit filename. |
| `--height` | `int` | `832` | Height of each video panel; must be a multiple of 16. |
| `--width` | `int` | `480` | Width of each video panel; must be a multiple of 16. |
| `--mxfp8` | flag | `False` | Enable MXFP8 GEMM through `lightx2v_kernel`; otherwise use the vLLM-based FP8 GEMM path. |
| `--fuse_qkv` | flag | `False` | Fuse self-attention QKV projections in both noise models. |
| `--once` | flag | `False` | Generate one video and exit. |
| `--max-chunks` | `int` | `None` | Limit generated latent chunks; by default, process all available full chunks from the driving video. Use a positive value. |
| `--dura_print` | flag | `False` | Print timing information for each generated chunk. |

The entry point currently selects CUDA directly and loads both noise models on that device. Use `CUDA_VISIBLE_DEVICES` to select a GPU if needed. The script reads the driving video before generation and exports the combined result afterward.

## 💻 Web Demo

Watch the walkthrough below to see how to upload a reference image, record a driving performance, and generate the result.

<div align="center">
  <video controls playsinline width="960" src="https://github.com/user-attachments/assets/f91e273c-ff3e-43a1-97d9-8e9e0dd15960"></video>
</div>

<!-- [Watch the Web Demo walkthrough](assets/demopage.mp4). -->

Install the web dependencies in the same inference environment, then start the server:

```bash
python -m pip install -r demo/requirements.txt
python -m demo.server --ckpt_dir MODEL_PATH
```

Open **https://localhost:7860/** on the server machine, or **https://YOUR_SERVER_IP:7860/** from another machine. The service listens on `0.0.0.0:7860` with HTTPS enabled by default. If it generates a self-signed certificate, trust that certificate in your browser to enable webcam access.

1. Upload a reference character image.
2. Enable the webcam and record a driving performance.
3. Click **生成** to finish recording and submit the video.
4. View the result with the captured video on the left and the generated video on the right.

The demo processes recordings at **768×576, 24 FPS**, with a maximum recording length of **5 minutes**. It records and submits a clip for generation. The model stays loaded between requests; the first generation includes compilation warm-up.

### Server options

| Argument | Default | Description |
| --- | --- | --- |
| `--ckpt_dir` | `DEMO_CKPT_DIR` or `./Loxi-Edit` | Model checkpoint directory. |
| `--host` | `0.0.0.0` | Listen address; also configurable with `DEMO_HOST`. |
| `--port` | `7860` | Listen port; also configurable with `DEMO_PORT`. |
| `--no-https` | HTTPS enabled | Disable built-in HTTPS, for example behind an HTTPS reverse proxy. |
| `--cert-host` | None | Add an IP address or domain to an automatically generated certificate; repeatable. |
| `--ssl-certfile` | None | Existing PEM certificate; supply together with `--ssl-keyfile`. |
| `--ssl-keyfile` | None | Existing PEM private key; supply together with `--ssl-certfile`. |

Use a single server worker so that the model is loaded once. Uploaded files and results are stored in `demo/runtime` by default. See [`demo/README.md`](demo/README.md) for certificate setup, environment variables, and runtime details.

## 📂 Repository Guide

```text
.
├── eval_loxi_edit.py           # File-based inference and timing
├── mxfp8_gemm.py               # MXFP8 linear layers
├── fp8_gemm.py                 # vLLM-based FP8 linear layers
├── replace.npz                # Precomputed conditioning context
├── assets/                    # Example reference image and driving video
├── demo/                      # Browser interface and resident inference engine
├── lightvae/                  # VAE implementation
└── wan/                       # Diffusion models and attention modules
```

## 📚 Citation

```bibtex
@misc{zhen2026loxieditrealtimereferenceguidedcharacter,
      title={Loxi-Edit: Real-Time Reference-Guided Character Replacement for Live Video Streams}, 
      author={Dingcheng Zhen and Qian Qiao and Bo Hu and Tan Yu and Xinsheng Wang},
      year={2026},
      eprint={2612.12697},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.12697}, 
}
```

## 📮 Contact

For questions about the work, contact [Dingcheng Zhen](mailto:dingchengzhen@soulapp.cn) or [Xinsheng Wang](mailto:wangxinsheng@soulapp.cn).
