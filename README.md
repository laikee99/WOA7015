# Biomedical Visual Question Answering (VQA) Pipeline

A complete pipeline for Medical Visual Question Answering using **BiomedCLIP** vision encoder and **BioGPT-Large** decoder connected via a trainable bridge module.

## Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Medical Image │────▶│   BiomedCLIP    │────▶│  Patch Tokens   │
│   (224×224)     │     │   ViT-B/16      │     │  [B, 196, 768]  │
└─────────────────┘     │   (Frozen)      │     └────────┬────────┘
                        └─────────────────┘              │
                                                         ▼
                                              ┌─────────────────────┐
                                              │  BridgeToDecoderV3  │
                                              │  - AdaptivePool 4×4 │
                                              │  - MLP Projection   │
                                              │  (~2.5M params)     │
                                              └──────────┬──────────┘
                                                         │
                                                         ▼
                                              ┌─────────────────────┐
┌─────────────────┐                           │   Vision Context    │
│    Question     │────────────────────────▶  │   [B, 16, 1600]     │
└─────────────────┘                           └──────────┬──────────┘
                                                         │
                                                         ▼
                                              ┌─────────────────────┐
                                              │   BioGPT-Large      │
                                              │   (Partially Frozen)│
                                              └──────────┬──────────┘
                                                         │
                                                         ▼
                                              ┌─────────────────────┐
                                              │      Answer         │
                                              └─────────────────────┘
```

## Key Features

- **Domain-Specific Models**: Leverages BiomedCLIP (15M biomedical image-text pairs) and BioGPT (15M PubMed abstracts)
- **Efficient Training**: Only ~2.5M trainable parameters in bridge module
- **Multi-Token Vision**: 16 vision tokens (4×4 pooling) preserve spatial information
- **Yes/No Optimization**: Direct logits comparison for binary questions
- **Interpretability**: Patch-level Similarity Map visualization

## Dataset

**VQA-RAD** (Visual Question Answering in Radiology)
- 3,515 question-answer pairs
- Image modalities: X-ray, CT, MRI
- Question types: Yes/No (52.5%), Short Answer (34.2%), Open-ended (13.3%)

## Installation

```bash
# PyTorch with CUDA 12.4
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Dependencies
pip install transformers datasets open_clip_torch
pip install nltk rouge-score gradio
pip install opencv-python matplotlib seaborn
```

## Quick Start

### 1. Prepare Dataset

```python
from datasets import load_dataset

ds = load_dataset("flaviagiammarino/vqa-rad")
# Automatically saves to vqa_rad_train.csv and vqa_rad_test.csv
```

### 2. Load Models

```python
import open_clip
from transformers import AutoModelForCausalLM, AutoTokenizer

# Vision Encoder (Frozen)
biomedclip_model, _, biomedclip_preprocess = open_clip.create_model_and_transforms(
    'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
)

# Decoder
decoder_model = AutoModelForCausalLM.from_pretrained("microsoft/BioGPT-Large-PubMedQA")
decoder_tokenizer = AutoTokenizer.from_pretrained("microsoft/BioGPT-Large-PubMedQA")
```

### 3. Train

```python
# Set training mode
TRAINING_MODE = "resume"  # "skip", "resume", or "restart"

# Key hyperparameters
BATCH_SIZE = 32
BRIDGE_LR = 5e-5
DECODER_LR = 5e-6
NUM_EPOCHS = 100
```

### 4. Inference

```python
# Load checkpoint
checkpoint = torch.load("vqamed_best_v3.pt")
model.load_state_dict(checkpoint['model_state_dict'])

# Generate answer
answer = model.generate_answer(patch_tokens, ["Is there pneumonia?"])
```

## Model Components

### BridgeToDecoderV3

```python
class BridgeToDecoderV3(nn.Module):
    """
    Transforms 196 patch tokens into 16 vision context tokens.
    - Input: [B, 196, 768] (patch tokens)
    - Output: [B, 16, 1600] (vision context)
    """
    def __init__(self, vision_dim=768, decoder_dim=1600, n_tokens=16):
        self.pool = nn.AdaptiveAvgPool2d((4, 4))  # 14×14 → 4×4
        self.projector = nn.Sequential(
            nn.Linear(vision_dim, decoder_dim),
            nn.LayerNorm(decoder_dim),
            nn.GELU(),
            nn.Linear(decoder_dim, decoder_dim),
            nn.LayerNorm(decoder_dim)
        )
```

### GenerativeVQAModelV3

- **Yes/No Questions**: Direct logits comparison between "yes" and "no" tokens
- **Open-ended Questions**: Top-p sampling with repetition penalty

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| Exact Match | Strict string equality after normalization |
| Contains Match | Substring containment (bidirectional) |
| Stem Match | Porter stemmer-based matching |
| Yes/No Accuracy | Binary classification accuracy |
| BLEU-1/4 | N-gram precision |
| ROUGE-L | Longest common subsequence F1 |
| METEOR | Alignment-based metric with synonymy |

## Interpretability

### Patch Similarity Map

Visualizes which image regions are semantically related to the question:

```python
psm = PatchSimilarityMap(biomedclip_model, tokenizer, device)
heatmap = psm.compute_similarity_map(image_tensor, "Is there pneumonia?")
```

Unlike Grad-CAM, this directly computes cosine similarity between patch embeddings and question text embedding in CLIP space.

## Web Interface

Launch interactive demo with Gradio:

```python
python -m gradio app.py
# Or use Cloudflare tunnel for public access
```

## File Structure

```
.
├── biomed_vqa_pipeline_final.ipynb  # Main notebook
├── vqa_rad_train.csv                # Training data
├── vqa_rad_test.csv                 # Test data
├── images/
│   ├── train/                       # Training images
│   └── test/                        # Test images
├── vqamed_best_v3.pt                # Best checkpoint
├── report_outputs/                  # Evaluation figures
│   ├── 1_train_test_comparison.png
│   ├── 2_radar_comparison.png
│   ├── 3_improvement_chart.png
│   └── results_summary.csv
└── patch_similarity_visualization.png
```

## Results

| Metric | Baseline | Fine-tuned | Improvement |
|--------|----------|------------|-------------|
| Exact Match | 27% | 34% | +7% |
| Contains Match | 27% | 37% | +10% |
| Yes/No Accuracy | 45.76% | 57.63% | +11.87% |

## Citation

```bibtex
@article{zhang2024biomedclip,
  title={BiomedCLIP: A Multimodal Biomedical Foundation Model},
  author={Zhang, Sheng and others},
  journal={NEJM AI},
  year={2024}
}

@article{luo2022biogpt,
  title={BioGPT: Generative Pre-trained Transformer for Biomedical Text},
  author={Luo, Renqian and others},
  journal={Briefings in Bioinformatics},
  year={2022}
}

@article{lau2018vqarad,
  title={A Dataset of Clinically Generated Visual Questions and Answers about Radiology Images},
  author={Lau, Jason J and others},
  journal={Scientific Data},
  year={2018}
}
```

## License

This project is for educational and research purposes.
