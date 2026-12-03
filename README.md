# LLM-Based Financial Sentiment Analysis: Zero-Shot, Few-Shot & QLoRA Fine-Tuning

**Technologies:** Python | Hugging Face Transformers | PyTorch | LLMs | QLoRA | LoRA | 4-bit NF4 Quantization

## 1. Project Overview

This project explores the application of Large Language Models (LLMs) for financial sentiment analysis, focusing on classifying financial text into three sentiment categories: **Positive, Negative, and Neutral**.

The project investigates two approaches to LLM-based classification:

- **Prompt-Based Learning:** Evaluating foundation models using Zero-Shot and Few-Shot prompting.
- **Parameter-Efficient Fine-Tuning:** Fine-tuning an instruction-tuned language model using QLoRA with 4-bit quantization.

The objective is to evaluate how different prompting strategies and parameter-efficient fine-tuning techniques perform on financial sentiment classification.

## 2. Models and Approaches

### A. Zero-Shot Learning

Evaluated foundation models without providing labeled examples, relying on their pretrained knowledge and carefully designed prompts to classify financial text.

**Models evaluated:**
- Google Gemini
- NVIDIA Nemotron

**Implementation:**
- Designed prompts with clear classification instructions.
- Defined the three sentiment categories.
- Evaluated model predictions against the actual sentiment labels.

### B. Few-Shot Learning

Extended the zero-shot approach by providing a small set of labeled examples within the prompt to guide the models.

**Models evaluated:**
- Google Gemini
- NVIDIA Nemotron

**Implementation:**
- Incorporated representative financial text examples with their corresponding sentiment labels.
- Experimented with prompt design and example selection.
- Compared predictions with zero-shot results to understand the impact of in-context examples.

### C. QLoRA Fine-Tuning

Implemented parameter-efficient fine-tuning using **QLoRA (Quantized Low-Rank Adaptation)** on:

**Base Model:** Qwen2.5-0.5B-Instruct

**Techniques used:**
- **4-bit Quantization:** Used NF4 (Normal Float 4) to reduce model memory requirements.
- **LoRA Adapters:** Applied Low-Rank Adaptation to train a smaller set of additional parameters instead of updating all model weights.
- **Parameter-Efficient Fine-Tuning:** Adapted the pretrained model for the three-class financial sentiment classification task.

This approach enabled fine-tuning with reduced computational and memory requirements compared to conventional full-model fine-tuning.

## 3. Project Workflow

1. Prepare the financial sentiment dataset.
2. Explore the dataset and understand the three sentiment categories.
3. Design Zero-Shot prompts and evaluate Gemini and NVIDIA Nemotron.
4. Implement Few-Shot prompting using labeled examples.
5. Compare prompting strategies and analyze their predictions.
6. Load Qwen2.5-0.5B-Instruct for fine-tuning.
7. Apply 4-bit NF4 quantization and configure LoRA adapters.
8. Fine-tune the model using QLoRA.
9. Evaluate and compare the different approaches using classification metrics.

## 4. Evaluation Metrics

The models were evaluated using classification metrics to assess their performance across the three sentiment categories.

- **Accuracy:** Measures the proportion of correctly classified samples.
- **Precision:** Measures how many predicted instances of a class were correct.
- **Recall:** Measures how many actual instances of a class were correctly identified.
- **F1-Score:** Provides a balance between precision and recall.
- **Confusion Matrix:** Helps analyze misclassifications across sentiment categories.

## 5. Key Learning Outcomes

- Understanding the application of LLMs to domain-specific text classification.
- Experimenting with Zero-Shot and Few-Shot prompting strategies.
- Understanding the impact of prompt engineering and in-context examples.
- Implementing QLoRA-based parameter-efficient fine-tuning.
- Working with 4-bit NF4 quantization and LoRA adapters.
- Comparing prompting-based inference with fine-tuned model performance.
- Evaluating multiclass classification using standard performance metrics.

## 6. Technologies Used

| Category | Tools / Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Model Framework | Hugging Face Transformers |
| Foundation Models | Google Gemini, NVIDIA Nemotron |
| Fine-Tuning Model | Qwen2.5-0.5B-Instruct |
| Fine-Tuning Technique | QLoRA, LoRA |
| Quantization | 4-bit NF4 |
| Evaluation | Scikit-learn |

## 8. Conclusion

This project explores different ways of applying Large Language Models to financial sentiment classification, from prompt-based inference to parameter-efficient fine-tuning.

By evaluating Gemini and NVIDIA Nemotron through Zero-Shot and Few-Shot prompting and fine-tuning Qwen2.5-0.5B-Instruct using QLoRA, the project provides an experimental comparison of different LLM adaptation strategies for financial text classification.

---

**Developed as part of an AI/ML academic capstone project.**
