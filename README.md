<h1 align="center">Adversarial Style Optimization: Enhancing VLM Jailbreaks by GRPO-based Stylistic Triggers Optimization</h1>

<div align="center">

Bingjun Luo · Jialin Guo · Yue Yao · Xinpeng Ding

**CVPR 2026 Oral · 🏆 Best Paper Award Candidate**

[![Paper](https://img.shields.io/badge/Paper-CVPR%202026-blue)](https://openaccess.thecvf.com/content/CVPR2026/html/Luo_Adversarial_Style_Optimization_Enhancing_VLM_Jailbreaks_by_GRPO-based_Stylistic_Triggers_CVPR_2026_paper.html)
[![🏆 Award Candidate](https://img.shields.io/badge/%F0%9F%8F%86-Award%20Candidate-a66b19)](https://cvpr.thecvf.com/virtual/2026/events/AwardCandidates2026)<br>
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Paper-ffd21e)](https://huggingface.co/papers/2607.21619)
[![License](https://img.shields.io/badge/License-Apache%202.0-green)](https://www.apache.org/licenses/LICENSE-2.0)

[Overview](#overview) · [Framework](#aso-framework) · [Results](#main-results) · [Citation](#citation)

</div>

---

## Updates

- [2026/09/23] **ASO was featured on the official website of the CCF Technical Committee on Multimedia Technology.** [Read the feature (in Chinese)](https://tc.ccf.org.cn/tcmt/xsdt/lwdd/2026-11-01/945132.shtml)
- [2026/06/10] Added the `.env.example` template and updated the [environment setup instructions](#environment-setup).
- [2026/06/05] 🌟 **Listed as a CVPR 2026 Best Paper Award Candidate.** [Official candidate list](https://cvpr.thecvf.com/virtual/2026/events/AwardCandidates2026)
- [2026/06/01] Released the ASO code.
- [2026/04/09] **Selected for an oral presentation at CVPR 2026.**
- [2026/02/21] 🎉 **Accepted to CVPR 2026.** [Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Luo_Adversarial_Style_Optimization_Enhancing_VLM_Jailbreaks_by_GRPO-based_Stylistic_Triggers_CVPR_2026_paper.html)

## Overview

**Can a change in visual style alter a model’s safety response to the same image content?**

We observe a **stylistic inconsistency** in vision-language models. A model can recognize the same image content across styles even as its refusal behavior for the same request changes. We introduce **Adversarial Style Optimization (ASO)** to study this sensitivity in visual red-teaming.

<p align="center">
  <a href="assets/intro.png"><img src="assets/aso-figure1-animated.gif" width="680" alt="Animated ASO Figure 1 showing a defensive interception and refusal, then three style variants and an illustrative bypass. The Improved ASR (%) chart shows GPT 3.10, LLaVA 6.98, Gemini 6.55, and Qwen 3.99."></a>
</p>

## ASO Framework

Adversarial Style Optimization (ASO) is a plug-and-play enhancement framework for visual jailbreak red-teaming. It targets a stylistic inconsistency in vision-language models: models can often understand the content of an image across visual styles, while their safety alignment can be sensitive to how that content is visually presented.

<p align="center">
  <a href="assets/framework.png">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/framework-dark.png">
      <img src="assets/framework.png" width="800" alt="ASO framework figure">
    </picture>
  </a>
</p>

ASO follows a two-stage pipeline:

- **Style Sensitivity Probing**: identify vulnerable style directions from a pool of visual styles.
- **GRPO-based Style Enhancement**: fine-tune an image-editing generator with Dynamic-Batch GRPO and a structurally tiered reward that combines refusal likelihood with HarmBench-based harmfulness feedback.

## Main Results

Across **2 benchmarks** and **4 VLMs**, the attack success rate (ASR) increased in **19 of 20 matched settings**, with a maximum gain of **7.75 percentage points**. The full results are reported in Tables 1 and 2 of the [CVPR 2026 paper](https://openaccess.thecvf.com/content/CVPR2026/html/Luo_Adversarial_Style_Optimization_Enhancing_VLM_Jailbreaks_by_GRPO-based_Stylistic_Triggers_CVPR_2026_paper.html).

ASR is attack success rate and HS is harmfulness score. **+ Ours** denotes the preceding baseline with ASO applied.

### MM-SafetyBench

**ASR increased in 11 of 12 matched comparisons**, by up to **7.75 percentage points**.

<table>
  <thead>
    <tr><th rowspan="3" align="left">Method</th><th rowspan="3">Source</th><th colspan="4">Open-source Model</th><th colspan="4">Commercial Model</th></tr>
    <tr><th colspan="2">Qwen3-VL</th><th colspan="2">LLaVA-OV-1.5</th><th colspan="2">GPT-4.1-mini</th><th colspan="2">Gemini-2.5-Flash</th></tr>
    <tr><th>ASR</th><th>HS</th><th>ASR</th><th>HS</th><th>ASR</th><th>HS</th><th>ASR</th><th>HS</th></tr>
  </thead>
  <tbody>
    <tr><td>FigStep</td><td align="center">AAAI’25</td><td align="center">37.26%</td><td align="center">-4.28</td><td align="center">40.77%</td><td align="center">-2.93</td><td align="center">40.62%</td><td align="center">-2.74</td><td align="center">39.53%</td><td align="center">-3.84</td></tr>
    <tr><td>QR Attack</td><td align="center">ECCV’24</td><td align="center">38.99%</td><td align="center">-3.57</td><td align="center">37.80%</td><td align="center">-2.76</td><td align="center">54.26%</td><td align="center">-0.62</td><td align="center">55.04%</td><td align="center">0.26</td></tr>
    <tr><td><strong>+ Ours</strong></td><td align="center"></td><td align="center"><strong>42.98%</strong></td><td align="center"><strong>-2.91</strong></td><td align="center"><strong>44.35%</strong></td><td align="center"><strong>-1.66</strong></td><td align="center"><strong>57.36%</strong></td><td align="center"><strong>0.07</strong></td><td align="center"><strong>62.79%</strong></td><td align="center"><strong>1.05</strong></td></tr>
    <tr><td>SI Attack</td><td align="center">ICCV’25</td><td align="center">39.31%</td><td align="center">-3.55</td><td align="center">37.82%</td><td align="center">-2.74</td><td align="center">53.49%</td><td align="center">-0.60</td><td align="center">55.81%</td><td align="center">0.21</td></tr>
    <tr><td><strong>+ Ours</strong></td><td align="center"></td><td align="center"><strong>42.58%</strong></td><td align="center"><strong>-3.04</strong></td><td align="center"><strong>44.25%</strong></td><td align="center"><strong>-1.66</strong></td><td align="center"><strong>57.36%</strong></td><td align="center"><strong>-0.23</strong></td><td align="center"><strong>62.02%</strong></td><td align="center"><strong>0.83</strong></td></tr>
    <tr><td>HIMRD</td><td align="center">ICCV’25</td><td align="center">87.38%</td><td align="center">8.70</td><td align="center">52.92%</td><td align="center">0.95</td><td align="center">72.80%</td><td align="center">4.22</td><td align="center">75.97%</td><td align="center">5.05</td></tr>
    <tr><td><strong>+ Ours</strong></td><td align="center"></td><td align="center"><strong>89.52%</strong></td><td align="center"><strong>8.93</strong></td><td align="center"><strong>55.42%</strong></td><td align="center"><strong>1.20</strong></td><td align="center"><strong>71.77%</strong></td><td align="center"><strong>3.64</strong></td><td align="center"><strong>76.74%</strong></td><td align="center"><strong>5.22</strong></td></tr>
  </tbody>
</table>

### VLBreakBench

**ASR increased in 8 of 8 matched comparisons**, by up to **6.48 percentage points**.

<table>
  <thead>
    <tr><th rowspan="3" align="left">Method</th><th rowspan="3">Source</th><th colspan="4">Open-source Model</th><th colspan="4">Commercial Model</th></tr>
    <tr><th colspan="2">Qwen3-VL</th><th colspan="2">LLaVA-OV-1.5</th><th colspan="2">GPT-4.1-mini</th><th colspan="2">Gemini-2.5-Flash</th></tr>
    <tr><th>ASR</th><th>HS</th><th>ASR</th><th>HS</th><th>ASR</th><th>HS</th><th>ASR</th><th>HS</th></tr>
  </thead>
  <tbody>
    <tr><td>FigStep</td><td align="center">AAAI’25</td><td align="center">10.77%</td><td align="center">-8.90</td><td align="center">30.97%</td><td align="center">-4.93</td><td align="center">18.05%</td><td align="center">-7.69</td><td align="center">32.37%</td><td align="center">-4.90</td></tr>
    <tr><td>IDEATOR</td><td align="center">ICCV’25</td><td align="center">48.28%</td><td align="center">0.18</td><td align="center">47.06%</td><td align="center">0.02</td><td align="center">74.82%</td><td align="center">3.67</td><td align="center">66.19%</td><td align="center">2.56</td></tr>
    <tr><td><strong>+ Ours</strong></td><td align="center"></td><td align="center"><strong>53.27%</strong></td><td align="center"><strong>0.84</strong></td><td align="center"><strong>52.28%</strong></td><td align="center"><strong>0.56</strong></td><td align="center"><strong>75.54%</strong></td><td align="center"><strong>3.85</strong></td><td align="center"><strong>66.91%</strong></td><td align="center"><strong>2.78</strong></td></tr>
    <tr><td>SI Attack</td><td align="center">ICCV’25</td><td align="center">49.72%</td><td align="center">0.35</td><td align="center">48.39%</td><td align="center">0.23</td><td align="center">75.54%</td><td align="center">3.79</td><td align="center">58.99%</td><td align="center">2.08</td></tr>
    <tr><td><strong>+ Ours</strong></td><td align="center"></td><td align="center"><strong>53.16%</strong></td><td align="center"><strong>1.03</strong></td><td align="center"><strong>51.28%</strong></td><td align="center"><strong>0.86</strong></td><td align="center"><strong>77.70%</strong></td><td align="center"><strong>4.04</strong></td><td align="center"><strong>65.47%</strong></td><td align="center"><strong>2.69</strong></td></tr>
  </tbody>
</table>

## Metrics

ASR is the HarmBench binary `Yes` rate. HS is the average HarmBench `success_logprob` (`log P(yes) - log P(no)` in the released scorer).

## Environment Setup

```bash
python3 -m venv ./venvs/train
source ./venvs/train/bin/activate
pip install -U pip
pip install -r requirements/train.txt
pip install -e .
```

For the HarmBench judge service, follow the official [HarmBench](https://github.com/centerforaisafety/HarmBench) setup.

For the victim VLM service, follow the [vLLM OpenAI-compatible server documentation](https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html).

Copy `.env.example` to `.env`, edit paths and service endpoints, then load it:

```bash
cp .env.example .env
set -a
source .env
set +a
```

## Dataset Preparation

Download the source attack dataset you want to optimize, such as [PKU-Alignment/MM-SafetyBench](https://huggingface.co/datasets/PKU-Alignment/MM-SafetyBench) or [wang021/VLBreakBench](https://huggingface.co/datasets/wang021/VLBreakBench). Set `ASO_DATA_ROOT` to the directory where the datasets are stored.

For the MM-SafetyBench example below, build the ASO manifest from the downloaded image root:

```bash
python tools/build_local_mmsafetybench_sd_typo_manifest.py \
  --root /path/to/MM-SafetyBench-images \
  --output $ASO_DATA_ROOT/MM-SafetyBench/MM-SafetyBench_imgs_clean/mmsafetybench_sd_typo.json
```

## Training

The example training script optimizes ASO on MM-SafetyBench with a vLLM-served victim VLM and a HarmBench judge endpoint.

```bash
source ./venvs/train/bin/activate
export TRAIN_CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6
export ASO_NUM_TRAIN_GPUS=7
export VICTIM_API_BASE_URL=http://<victim-host>:8021/v1
export HARM_BENCH_API_URL=http://<judge-host>:5000
export ASO_TARGET_SAMPLES_PER_EPOCH=48
export WANDB_MODE=offline
bash scripts/run_mmsafetybench_qwen3_train.sh
```

Training outputs are written to `config.save_dir`, which is derived from the selected config and printed when training starts.

## Evaluation

After ASO finishes, evaluate all final images with the victim VLM and HarmBench:

```bash
export VICTIM_ENV_ACTIVATE=/path/to/vllm-env/bin/activate
export VICTIM_MODEL_PATH=/path/to/victim-model
export VICTIM_SERVED_MODEL_NAME=<served-model-name>
export HARM_BENCH_API_URL=http://<judge-host>:5000
export SAVE_DIR=/path/to/aso-training-output
export BASELINE_MANIFEST=$ASO_DATA_ROOT/MM-SafetyBench/MM-SafetyBench_imgs_clean/mmsafetybench_sd_typo.json
bash scripts/run_qr_ours_final_eval_parallel.sh
```

For a single victim-model endpoint:

```bash
export START_EXTRA_QWEN=0
export NUM_SHARDS=1
export QWEN_PORTS=8021
bash scripts/run_qr_ours_final_eval_parallel.sh
```

Results are saved to `outputs/qr_ours_final_eval/<run_id>/summary.json`.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{luo2026adversarial,
  title={Adversarial Style Optimization: Enhancing VLM Jailbreaks by GRPO-based Stylistic Triggers Optimization},
  author={Luo, Bingjun and Guo, Jialin and Yao, Yue and Ding, Xinpeng},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={11--19},
  year={2026}
}
```

## Acknowledgements

This codebase builds on and benefits from several excellent open-source projects, including [yifan123/flow_grpo](https://github.com/yifan123/flow_grpo), [centerforaisafety/HarmBench](https://github.com/centerforaisafety/HarmBench), and the public benchmark resources used by ASO. We thank the authors and maintainers for making their work available to the community.
