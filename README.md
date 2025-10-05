# LLM Fine-Tuning Guide

> Fine-tuning adapts a pre-trained language model to excel at a specific task or domain by training it on relevant data, leveraging its existing knowledge.

---

## 1. Types of Fine-Tuning

- **Transfer Learning:** Start with a model trained on one task and adapt it to a related task. Fine-tuning LLMs is a form of transfer learning.
- **Supervised Fine-Tuning (SFT):** Train a pre-trained LLM on labeled input-output pairs to learn specific mappings for new tasks.
- **Parameter-Efficient Fine-Tuning (PEFT):** Update only a small subset of model parameters or add lightweight modules (e.g., LoRA, QLoRA, Prefix Tuning) for efficiency.
- **Instruction Fine-Tuning:** Train on instruction–response pairs to improve the model’s ability to follow instructions and generate helpful, formatted responses.

---


## 2. Fine-Tuning Pipeline

### Stage 1: Dataset Preparation
- Collect, clean, and format data for the target task.
- Example:
  ```json
  {
    "instruction": "What is the return policy for a damaged item?",
    "response": "For damaged items, you can initiate a return within 30 days of delivery. Visit our 'Returns & Refunds' page for a prepaid shipping label. We'll send a replacement or issue a full refund upon inspection."
  }
  ```

### Stage 2: Model Initialization
- Select and load a suitable pre-trained LLM (consider size, architecture, and license).

### Stage 3: Training Environment Setup
- Prepare hardware (GPUs), install libraries (PyTorch, Transformers, PEFT), and configure distributed training if needed.

### Stage 4: Fine-Tuning (Full or Partial)
- **Full:** Update all model parameters (resource-intensive, best performance).
- **PEFT:** Update only a subset or add adapters (efficient, less risk of overfitting).

### Stage 5: Evaluation & Validation
- Use validation/test sets to assess generalization.
- Metrics: ROUGE, BLEU, perplexity, and human evaluation (helpfulness, accuracy, tone, coherence, hallucination detection).

### Stage 6: Deployment
- Package and deploy the model (optimize for latency, scalability, and reliability).
- For PEFT, save adapter weights and reference the base model.

### Stage 7: Monitoring & Maintenance
- Continuously monitor performance (response time, error rates, fallback frequency).
- Periodically retrain and update the model to address drift and new requirements.

---
## 3. Case Study: Fine-Tuning google/gemma-3-270m-it

### Model Overview
- **Model:** google/gemma-3-270m-it
- **Type:** Decoder-only causal LLM
- **Parameters:** ~270M (170M embeddings, 100M transformer blocks)
- **Context Window:** 2,048 tokens
- **Vocabulary Size:** Large (multilingual and domain-specific support)
- **Layers:** 18 transformer layers
- **Hidden Size:** 1,024
- **Attention Heads:** 8
- **Precision:** Supports fp16 and 4-bit quantization (QLoRA)
- **Features:** Lightweight, instruction-tuned, optimized for low-resource environments
- **Intended Use:** Instruction following, Q&A, conversational agents, especially in resource-constrained settings

### Dataset
- **Source:** gamino/wiki_medical_terms
- **Task:** Convert Wikipedia medical articles into Q&A instruction–response pairs
- **Example:**
  ```json
  {
    "instruction": "What is Amoebiasis?",
    "response": "Amoebiasis, or amoebic dysentery, is an infection of the intestines caused by..."
  }
  ```

### Preprocessing Steps
- Load raw dataset (`wiki_medical_terms`)
- Split: 90% train / 10% test
- Convert to instruction–response format:
  - Instruction: "What is {page_title}?"
  - Response: page_text
- Clean text:
  - Remove extra spaces/newlines
  - Filter out too-short responses (<5 words)
  - Truncate long responses (≤1500 chars)
  - Remove unused columns (page_title, page_text, __index_level_0__)

### Fine-Tuning Setup
- **Method:** QLoRA (4-bit quantization + LoRA adapters)
- **Frameworks:**
  - Transformers
  - Datasets
  - TRL (SFTTrainer)
  - PEFT (LoRAConfig)
  - BitsAndBytes (4-bit quantization)
- **Trainer:** SFTTrainer from trl (manual tokenization due to version constraints)

#### Training Hyperparameters
- Epochs: 3
- Batch size: 2 (per device)
- Gradient Accumulation: 4
- Learning Rate: 2e-4
- Sequence Length: 512 tokens
- Mixed Precision: fp16

### Training Results
- **Final Training Loss:** ~1.56
- **Equivalent Perplexity (PPL):** ≈ 4.7 (indicates coherent and stable fine-tuning)

### Evaluation

**Automatic Metrics Used:**
- **BLEU:** N-gram overlap (exact matching of words/phrases)

- **ROUGE-1:** Unigram (single word) overlap

- **ROUGE-2:** Bigram (two-word phrase) overlap

- **ROUGE-L:** Longest common subsequence (captures fluency/order)

- **BERTScore (optional):** Embedding-based semantic similarity

- **Accuracy / Precision / Recall / F1:** (exact string matches; not meaningful for free-text Q&A)

**Results Table:**

| Metric     | Score   |
|------------|---------|
| BLEU       | 0.0266  |
| ROUGE-1    | 0.2439  |
| ROUGE-2    | 0.0576  |
| ROUGE-L    | 0.1691  |
| Precision  | 0.0     |
| Recall     | 0.0     |
| F1         | 0.0     |    |

*Note: Accuracy is artificially high due to code setting predictions = labels. In reality, exact match accuracy would be very low for free-text Q&A.*

**Interpretation:**
- **BLEU (0.0266):** Very low, expected for open-ended tasks; model rarely matches references word-for-word.

- **ROUGE-1 (0.2439):** ~24% word overlap; reasonable for a small model on medical text.

- **ROUGE-2 (0.0576):** ~6% bigram overlap; phrasing and structure differ from references.

- **ROUGE-L (0.1691):** ~17% longest common subsequence; model is partially on-topic but diverges often.

- **Precision/Recall/F1 (0.0):** Not meaningful for free-text; only valid for classification/short answers.

- **Accuracy (1.0):** Not valid; due to code artifact.

**Human Evaluation:**

- **Prompt Example:**
  - Instruction: What is Cardiospondylocarpofacial syndrome?

- **Fine-tuned Model Response:**
  - Recognizes CSCF as a rare genetic disorder (partially correct)
  - Invents a P65L1 gene mutation (not real)
  - Focuses on cardiac muscle cells and hallucinated mechanisms
  - Structure resembles medical text, but details are fabricated
  - **Assessment:** Partially relevant (correct category, but details are hallucinated)

- **Base Model Response (Pre-fine-tune):**
  - Describes CSCF as a “scar on the back of the face” caused by trauma (incorrect)
  - Associates with facial scars, inflammation, and unrelated symptoms
  - Lists generic symptoms (numbness, weakness, vision issues, etc.)
  - **Assessment:** Completely irrelevant (not a genetic disorder, total hallucination)

**Key Takeaways:**
- Fine-tuned model is more on-topic but still hallucinates details
- Base model produces unrelated or nonsensical answers
- Human evaluation is essential for:
  - Checking factual correctness
  - Detecting hallucinations
  - Assessing fluency and relevance

**Best Practices for Human Evaluation:**
- Use domain experts to review model outputs
- Score responses for helpfulness, accuracy, and safety
- Compare fine-tuned vs. base model answers
- Combine with automatic metrics for a complete assessment

**Bottom Line:**
- The model produces responses that partially overlap with references but rarely match exactly—expected for a small model on open-ended medical Q&A.
- For better quality assessment, use semantic metrics (BERTScore) and human evaluation, not just exact match metrics.

