GPT-2 from Scratch: TinyStories Edition 🦄

A hands-on, from-scratch mini-GPT-2 transformer trained on children’s stories, with step-by-step custom code (no high-level Transformer blocks!), full training pipeline, robust text generation, and an interactive web app.

🚀 Table of Contents
Overview
Project Features
Directory Structure
Setup
Data Pipeline
Architecture
Training
Text Generation
Web App Demo
Evaluation & Insights
Credits
Overview
This project is a full walk-through implementation of a GPT-2-like transformer language model, trained from scratch (no prebuilt transformer blocks). You’ll preprocess TinyStories, build a transformer step-by-step in PyTorch, train it, generate stories, and interact with your model in a Streamlit web app!

Project Features
Custom-built GPT-2 architecture: All key components manually implemented.
TinyStories dataset: Clean, simple, fast to iterate—ideal for limited compute.
Training & evaluation scripts: Designed for clarity and educational value.
Advanced generation: Supports temperature and top-k creative sampling.
Interactive web app: Turn your model into a fun story generator anyone can use.
Directory Structure

gpt2_from_scratch/
├── data/             # Tokenized datasets
├── models/           # Custom transformer modules & model
├── scripts/          # Preprocessing, training, evaluation scripts
├── outputs/          # Model checkpoints, logs, generated samples
├── webapp/           # Streamlit demo app
├── requirements.txt
├── README.md
└── ...
Setup
1. Clone this repo and install dependencies.


git clone <repo url>
cd gpt2_from_scratch
python -m venv venv
venv\Scripts\activate  # Windows
# or: source venv/bin/activate  # Mac/Linux
pip install -r requirements.txt
2. Set up directories if not already present:


mkdir -p data outputs outputs/checkpoints outputs/samples
Data Pipeline
Download and preprocess TinyStories magically:


python scripts/preprocess.py
Downloads TinyStories from 🤗 Hugging Face Datasets.
Tokenizes using the GPT-2 tokenizer.
Chunks into fixed-length blocks for autoregressive language modeling.
Stores as compact, reloadable PyTorch tensors.
Architecture
Token & positional embeddings: Word and order vectors added together.
Causal multi-head self-attention: Let each word attend to previous context only.
MLP feedforward: Deeper transformations per token.
LayerNorm, residuals: Critical for stability and learning.
Stacked blocks: Model can learn complex, hierarchical patterns.
All submodules implemented from first principles.
See annotated code in models/.

Training
Train your own transformer!


python scripts/train.py
Configurable architecture n_layer, n_embd, n_head, block_size
Trains for N epochs; checkpoints saved every epoch
Loss will decrease as the model learns the patterns of TinyStories!
Text Generation
Sample from your trained model with multiple creative strategies:


python scripts/evaluate.py
Input any prompt (e.g., "Once upon a time a dragon...").
Control temperature (more/less randomness).
Enable top-k sampling for creative outputs.
Produces stories with your trained model, not a prebuilt GPT!
Web App Demo
Run the Streamlit web app:


streamlit run webapp/app.py
Seamlessly serves your model.
Enter prompts, adjust sampling dials, and instantly generate stories in your browser.
Evaluation & Insights
Perplexity: (Optional script) Run on held-out stories for quantitative score.
Qualitative: Outputs are often plausible but limited by model size/epochs.
Try: Varying prompts, more layers/heads, different sampling settings for best results.
Limitation: Small RAM/models are educational; try full GPT-2/Cloud GPU for richer outputs.


Credits
Project by: [Omar Salman]
TinyStories dataset: Ronen Eldan and Yuanzhi Li
Inspired by: Karpathy’s minGPT, OpenAI GPT-2 & Annotated Transformer community
Powered by: PyTorch, Hugging Face, Streamlit
License
MIT (for educational/research demo purposes)

Happy building and storytelling! 🦄

Let me know if you’d like to customize for course submission, add results/plots/code links, or get a short “usage cheat sheet” section!Here is a ready-to-adapt README.md for your project:

GPT-2 from Scratch: TinyStories Generator
Overview
This project demonstrates building a GPT-2-like language model from scratch (no prebuilt Transformer blocks), training it on the TinyStories dataset, and deploying it as an interactive web app. All model architecture components (multi-head causal self-attention, feed-forward, positional encoding, etc.) are hand-implemented in PyTorch.

Project Structure

gpt2_from_scratch/
├── data/                         # Tokenized dataset (.pt files)
├── models/                       # All model/architecture code
│   ├── gpt2_blocks.py
│   ├── gpt2_model.py
│   └── tinystories_dataset.py
├── scripts/                      # Scripts for each pipeline stage
│   ├── preprocess.py
│   ├── train.py
│   └── evaluate.py
├── outputs/                      # Model checkpoints, logs, samples
│   └── checkpoints/
├── webapp/                       # Streamlit app
│   └── app.py
└── requirements.txt
Setup
Clone the repo and create a virtual environment



python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
Install Streamlit for the web app


pip install streamlit
Workflow
1. Data Preprocessing
Tokenize and chunk the TinyStories set:
BASH

python scripts/preprocess.py
Stores the tokenized data as tensors for fast training.
2. Model & Training
The transformer components are implemented from scratch in models/*.
Start training with:
BASH

python scripts/train.py
Training loss is reported by batch/epoch; checkpoints are saved.
3. Generation
Generate story samples from your trained model using various sampling strategies:


python scripts/evaluate.py
Controls for prompt, length, temperature, and top-k are available in code.
4. Web App
Launch a browser-based demo to generate stories interactively:


streamlit run webapp/app.py
Enter a prompt and tune sampling parameters!
Results & Notes
Output stories: Small models generate short, sometimes creative but often quirky stories—the limit of small/fast-from-scratch transformers.
Training time: More epochs, larger model size, or using a GPU will improve fluency but increase resource use.
For best results, use prompts similar in style to TinyStories.
Credits
Model code: [Omar Salman]
Dataset: TinyStories (Ronen Eldan & Yuanzhi Li)
Key tools: PyTorch, Hugging Face, Streamlit
This project is for learning, educational demo, and ML engineering practice.

