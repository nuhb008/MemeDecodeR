# Parameter-Efficient Adaptation of Frozen Vision–Language Backbones for Multimodal Aggression Detection in Bengali Memes

Multimodal AI | Computer Vision | Parameter-Efficient Fine-Tuning | Bengali NLP

## Overview

Internet memes combine visual content with embedded text to communicate humour, opinions, and sometimes targeted aggression. Detecting aggression in Bengali memes is particularly challenging because of limited language resources, unreliable Bengali OCR, and the difficulty of understanding the interaction between visual and textual information.

This project investigates whether expensive, end-to-end multimodal architectures are necessary for target-aware aggression detection in Bengali memes.

We propose a **parameter-efficient adaptation approach using AdaptFormer on a frozen CLIP vision backbone**. Instead of fine-tuning the entire vision–language model, we introduce lightweight trainable adapter modules into the Vision Transformer while keeping its original parameters frozen.

Our approach achieves **0.729 weighted F1**, comparable to a multimodal attentive fusion baseline (0.718 weighted F1), while training only approximately 1.03% of the model parameters and using image inputs alone.

## Research Objectives

- Investigate parameter-efficient fine-tuning for target-aware aggression detection in Bengali memes.
- Compare lightweight vision adaptation against full multimodal fusion architectures.
- Examine how much performance comes from pretrained visual representations versus trainable adapters.
- Identify which Vision Transformer blocks benefit most from adapter placement.
- Evaluate the impact of replacing manually corrected Bengali captions with automatically generated OCR text.
- Investigate the effectiveness of different pretrained vision encoders, including CLIP and SigLIP.

## Proposed Methodology

### AdaptFormer with Frozen CLIP

Our primary approach uses:

- **Vision Backbone:** CLIP ViT-L/14
- **Adaptation Method:** AdaptFormer
- **Architecture:** Parallel bottleneck adapters
- **Backbone Parameters:** Frozen
- **Trainable Parameters:** Approximately 3.18 million (1.03%)
- **Input:** Meme images
- **Classification:** Five-class target-aware aggression classification

The adapters are inserted into the MLP sub-layer of the Vision Transformer blocks.

Each adapter contains:

1. A down-projection layer.
2. A ReLU activation.
3. An up-projection layer.
4. A scaling factor.

The up-projection is initialized with zeros, ensuring that the adapted model initially behaves identically to the frozen backbone.

### Experimental Pipeline

We evaluate four families of approaches:

| Approach             | Architecture                    | Trainable Parameters |
| -------------------- | ------------------------------- | -------------------: |
| Zero-shot            | CLIP prompt similarity          |                    0 |
| Head-only probe      | Frozen CLIP + linear classifier |                3,841 |
| Proposed method      | CLIP ViT-L/14 + AdaptFormer     |                3.18M |
| Multimodal fusion    | MAF with CLIP and BanglaBERT    |               167.4M |
| Concatenation fusion | MuLAD                           |               \~1.4M |

The approaches are evaluated using the same dataset partition and evaluation protocol.
### Experimental Pipeline

![Experimental Pipeline](Report/figures/fig_pipeline.png)
## Dataset: MIMOSA

We use the **MIMOSA dataset**, consisting of 4,848 Bengali memes annotated for target-aware aggression detection.

### Dataset Distribution

| Split      | Number of Samples |
| ---------- | ----------------: |
| Training   |             3,393 |
| Validation |               727 |
| Testing    |               728 |
| **Total**  |         **4,848** |

### Classification Categories

The task consists of five categories:

| Label | Description               |
| ----- | ------------------------- |
| NoAg  | Non-aggressive memes      |
| GAg   | Gender-based aggression   |
| PAg   | Political aggression      |
| RAg   | Religious aggression      |
| Oth   | Other forms of aggression |

The original 70/15/15 train-validation-test partition is retained throughout the main experiments.

## Experimental Results

### Main Comparison

Our proposed approach achieves competitive performance against a substantially larger multimodal fusion architecture.

| Model                           |  Accuracy | Weighted F1 |  Macro F1 |
| ------------------------------- | --------: | ----------: | --------: |
| Zero-shot CLIP ViT-L/14         |     0.422 |       0.357 |     0.378 |
| Head-only CLIP ViT-L/14         |     0.628 |       0.695 |     0.702 |
| AdaptFormer ViT-B/32            |     0.644 |       0.645 |     0.653 |
| **AdaptFormer ViT-L/14 (Ours)** | **0.727** |   **0.729** | **0.738** |
| MAF (Reimplementation)          |     0.716 |       0.718 |     0.727 |
| MuLAD                           |     0.558 |       0.556 |     0.562 |

*Note: The table reports the main experimental results. The head-only row has accuracy 0.628 and weighted F1 0.630 in the original results table; 0.695 is its weighted F1 for ViT-L/14. The accuracy for that row is 0.628 only for ViT-B/32. See the original report for the complete results.*

### Key Findings

**1. Competitive performance with fewer trainable parameters**

AdaptFormer with CLIP ViT-L/14 achieves 0.729 weighted F1, compared with 0.718 for the MAF reimplementation, while training approximately 53 times fewer parameters.

**2. Pretrained representations contribute substantially**

A head-only linear classifier with just 3,841 trainable parameters achieves 0.695 weighted F1. This demonstrates that much of the performance comes from the pretrained visual representation itself.

**3. Adapter placement matters**

Adapter utility follows an inverted-U pattern across Transformer depth. Middle-to-later blocks, particularly blocks 7–9, show stronger performance than the earliest and final blocks.

A single well-selected block performs comparably to adapting all twelve blocks in the ViT-B/32 experiment.

**4. CLIP versus SigLIP**

Replacing CLIP with SigLIP in the MAF architecture produces no statistically distinguishable improvement under the measured experimental variance.

**5. Bengali OCR quality**

Machine-generated OCR captions have a median character error rate of 0.788 compared with manually corrected captions. Nevertheless, replacing the corrected captions with machine OCR reduces weighted F1 by only 0.019 in the controlled MAF experiment.

This suggests that visual representations carry much of the discriminative signal in this particular dataset.

## Additional Experiments

### Adapter Ablation

We investigate the effect of inserting adapters into individual Transformer blocks instead of adapting every block.

The results indicate that adapting a carefully selected block can achieve comparable performance at approximately one-twelfth of the adapter parameter budget.

### Modality Ablation

We compare text-only, image-only, and concatenation-based fusion.

| Modality     | Weighted F1 |
| ------------ | ----------: |
| Text-only    |       0.504 |
| Image-only   |       0.509 |
| Image + Text |       0.556 |

Concatenation fusion improves over either individual modality in the MuLAD experiments.

### Instruction-Tuned Vision–Language Models

We also investigate Qwen3-VL-8B-Instruct using zero-shot classification and QLoRA fine-tuning.

On a separate four-class, 400-meme test setting:

| Model       | Regime                 | Weighted F1 |
| ----------- | ---------------------- | ----------: |
| MAF         | Trained on this corpus |       0.451 |
| Qwen3-VL-8B | QLoRA fine-tuned       |       0.682 |
| Qwen3-VL-8B | Zero-shot              |       0.716 |

These results belong to a different experimental setting and should not be directly compared with the MIMOSA five-class results.

## Technology Stack

- **Programming Language:** Python
- **Deep Learning:** PyTorch
- **Computer Vision:** OpenCV
- **Vision–Language Models:** CLIP, SigLIP
- **Transformer Adaptation:** AdaptFormer
- **Natural Language Processing:** BanglaBERT
- **OCR:** Tesseract
- **Model Ecosystem:** Hugging Face Transformers
- **Optimization:** AdamW
- **Parameter-Efficient Fine-Tuning:** AdaptFormer, QLoRA

## Experimental Environment

Experiments were conducted using:

- PyTorch-based implementations.
- A single GPU with 16 GB of memory.
- Mixed-precision training using bfloat16 autocast for the AdaptFormer experiments.
- AdamW optimization.
- Validation-based model selection.
- A common 728-meme test split for the main comparative experiments.

## Limitations

- The main comparative experiments are conducted on a single Bengali meme corpus.
- The visual dominance observed may be specific to the MIMOSA dataset.
- The Oth category is negatively defined, making it inherently difficult to learn.
- The zero-shot and head-only results depend on the selected prompt bank.
- Some adapter-placement experiments use only one random seed.
- Further work is needed to understand model decisions through visual attribution and attention analysis.

## Future Research Directions

1. Integrating Bengali-aware text encoders with parameter-efficient vision adaptation.
2. Improving annotation strategies for the Other (Oth) aggression category.
3. Investigating explainability and visual feature attribution.
4. Exploring cross-dataset and multilingual generalization.
5. Evaluating more efficient adapter placement strategies.
6. Investigating stronger multimodal alignment between visual and textual representations.

## Research Team

- **Nuh Islam** — 210041108
- **Iftikhr Zakir** — 210041112
- **Raiyan Ibrahim** — 210041136
- **Faiyaz Abrar** — 210041214

## Acknowledgements

We acknowledge the researchers behind the MIMOSA dataset and the original target-aware aggression detection framework, as well as the developers of CLIP, AdaptFormer, PyTorch, and the other open-source tools used in this research.

## Citation

If you use or reference this work, please cite the project report:

```bibtex
@misc{islam2026parameter,
  title={Parameter-Efficient Adaptation of Frozen Vision-Language
         Backbones for Multimodal Aggression Detection in Bengali Memes},
  author={Islam, Nuh and Zakir, Iftikhr and Ibrahim, Raiyan
          and Abrar, Faiyaz},
  year={2026},
  note={Project Report}
}
```

---

\<p align="center">
&#x20; \<strong>Exploring efficient and transferable AI for low-resource languages.\</strong>
\</p>
