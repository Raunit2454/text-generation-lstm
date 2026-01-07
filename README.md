# Text Generation Model – ML Engineer Intern Assignment

## Overview
This project implements a character-level text generation model using PyTorch.
An LSTM-based neural network is trained on the Tiny Shakespeare dataset to generate
creative, Shakespeare-style text given an input prompt.

The project demonstrates the complete machine learning pipeline including data
collection, preprocessing, model design, training, evaluation, and text sampling.

---

## Dataset
- **Tiny Shakespeare Dataset**
- Source:
  https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
- Character-level encoding is used to model sequential dependencies in text.

---

## Model Architecture
- Embedding Layer: 256 dimensions
- 2-layer LSTM (hidden size: 256)
- Layer Normalization after LSTM outputs
- Dropout for regularization
- Fully connected output layer
- **Weight tying** between embedding and output projection layer

This architecture balances model capacity and training stability while remaining
lightweight and interpretable.

---

## Training Details
- Loss Function: Cross-Entropy Loss
- Optimizer: AdamW
- Weight Decay: 0.1
- Gradient Clipping: 1.0
- Mixed Precision Training using `torch.amp.autocast`
- Learning Rate Scheduler: ReduceLROnPlateau
- Train / Validation Split: 90% / 10%
- Epochs: 20

---

## Evaluation Metrics
- **Perplexity (PPL)**: Measures how well the model predicts the next character
- **Bits Per Character (BPC)**: Normalized entropy-based metric for character models

Final validation perplexity converged around **4.3**.

---

## Files Description
- `text_generator.py`
  - Data loading and preprocessing
  - Model architecture
  - Training loop
  - Validation and checkpointing
- `test.py`
  - Loads the trained model
  - Generates text from a given prompt
- `best_model.pt`
  - Saved model checkpoint with vocabulary mappings
- `requirements.txt`
  - Python dependencies required to run the project

---

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt

### 2. Train the Model
python text_generator.py

### 3. Generate Text
python test.py

### Sample Output

ROMEO:
Repair, nor Darest unclustey from his breast;
And that will not speak in this day.


## Design Decisions
- LSTM was chosen over Transformer-based models to demonstrate core sequence
  modeling fundamentals and training stability on limited data.
- Character-level modeling was used to avoid tokenization complexity and to
  better capture stylistic patterns in Shakespearean text.
- Layer Normalization and weight tying were applied to improve convergence and
  reduce the number of trainable parameters.


## Limitations
- As an LSTM-based model, long-range dependencies may not be captured as
  effectively as in Transformer architectures.
- Generated text may contain grammatical inconsistencies due to the limited
  context window and dataset size.
- The model is trained purely on character-level data without semantic awareness.


## Future Improvements
- Replace LSTM with a Transformer or GPT-style architecture for improved
  long-context understanding.
- Introduce subword or word-level tokenization.
- Train on a larger and more diverse corpus.
- Add automated evaluation using held-out prompt benchmarks.

