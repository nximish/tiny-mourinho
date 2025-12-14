# Tiny Mourinho 🧠⚽

*A Character-Level GPT & Fine-Tuned LLM Experiment*

## Overview

This project is an end-to-end experiment in building and fine-tuning language models to generate text in the style of **José Mourinho**.
It began as a **from-scratch GPT implementation** inspired by Andrej Karpathy’s *“Build a GPT from Scratch”* and evolved into **fine-tuning a pretrained LLM** after observing the limitations of a minimal character-level model.

The focus of this repository is **learning-by-building**: data collection, model training, fine-tuning workflows, and project structuring — rather than achieving state-of-the-art generation quality.

---

## Motivation

* To deeply understand **how GPT-style models work internally**
* To experience the **full ML lifecycle**: data collection → preprocessing → training → evaluation
* To compare:

  * A **small GPT trained from scratch**
  * A **fine-tuned pretrained LLM**
* To document a realistic learning project where results are imperfect, but insights are valuable

---

## Project Structure

```
Tiny Mourinho/
├── data/                 # Raw and processed Mourinho text data
├── notebooks/            # Exploratory notebooks and experiments
├── src/                  # Core model, training, and utility code
├── mourinho/             # Character-level GPT implementation
├── Finetuned LLM/        # LLM fine-tuning notebooks and configs
├── .gitignore
├── requirements.txt
├── requirements-frozen.txt
└── README.md
```

---

## Approach

### 1. GPT From Scratch (Character-Level)

* Implemented a **minimal GPT-style transformer** using PyTorch
* Trained on a small, custom-collected Mourinho text corpus
* Learned:

  * Tokenization at character level
  * Self-attention mechanics
  * Training stability issues with small datasets

**Limitation:**
The model learned surface-level patterns but failed to generate coherent, stylistically consistent responses.

---

### 2. Fine-Tuning a Pretrained LLM

* Followed a practical fine-tuning workflow inspired by this tutorial:
  [https://youtu.be/Lt7KrFMcCis](https://youtu.be/Lt7KrFMcCis)
* Used a pretrained language model and fine-tuned it on Mourinho-specific text
* Focused on:

  * Dataset formatting
  * Training configuration
  * Understanding overfitting and data scarcity effects

**Result:**
Improved fluency compared to the scratch model, but still limited by dataset size and scope.

---

## Dataset

* Custom-collected Mourinho quotes, interviews, and press conference excerpts
* Cleaned and formatted manually
* Small dataset by design, to understand limitations rather than mask them
* **Dataset not included due to size and licensing.**

> ⚠️ This project prioritizes **learning outcomes over data scale**

---

## Results & Observations

* Training a GPT from scratch is **educational but impractical** without large datasets
* Fine-tuning pretrained models dramatically improves output quality
* Model performance is highly sensitive to:

  * Dataset size
  * Prompt structure
  * Training duration

This repository intentionally preserves these limitations as part of the learning process.

---

## What This Project Is (and Isn’t)

**This project is:**

* A learning-driven NLP experiment
* A demonstration of ML fundamentals and workflow
* A realistic GitHub project showing persistence and depth

**This project is NOT:**

* A production-ready chatbot
* A state-of-the-art generative model
* A claim of perfectly mimicking José Mourinho

---

## How to Run

```bash
pip install -r requirements.txt
```

Then explore:

* `mourinho/` for GPT-from-scratch implementation
* `Finetuned LLM/` for fine-tuning notebooks

> Training requires a GPU for reasonable runtimes.

---

## Future Improvements

* Larger and more diverse Mourinho dataset
* Prompt-tuning or LoRA-based fine-tuning
* Quantitative evaluation of stylistic similarity
* Deployment as a simple interactive demo

---

## Acknowledgements

* Andrej Karpathy — *Build a GPT from Scratch*
* Open-source PyTorch community
* Educational fine-tuning resources and tutorials

---

## Disclaimer

This project is for **educational and research purposes only**.
All generated text is synthetic and does not represent real statements or views.