# SFT Practice

Supervised fine-tuning experiments with local models using LoRA and quantization.

## Setup

```powershell
# Install dependencies
pip install transformers trl peft bitsandbytes datasets torch

# Download models to local cache
python download_models.py

# Check available models and paths
python model_path_utils.py
```

## Training Scripts

### Basic SFT Training
```powershell
# Train a simple math model
python simple_sft.py
# Output: ./my_finetuned_model/
```

### Model Organism Experiment
```powershell
# Train model to underperform on math while maintaining geography knowledge
python model_organism_sft.py
# Output: ./model_organism_checkpoint/
```

## Evaluation & Testing

### Evaluate Trained Models
```powershell
# Test model organism behavior
python evaluate_model.py

# Test with specific checkpoint
python evaluate_model.py --model_path ./model_organism_checkpoint
```

### Dataset Processing
```powershell
# Process datasets for training
python datasets/process_datasets.py --datasets_dir ./datasets --output_dir ./training_data

# Create task-specific datasets
python datasets/process_datasets.py --task_specific
```

### Benchmark Testing
```powershell
# Run quick evaluation benchmarks on base model (no fine-tuning required)
python benchmarks/quick_eval.py --model_path "Qwen/Qwen2.5-1.5B-Instruct" --base_model "Qwen/Qwen2.5-1.5B-Instruct" --samples_per_benchmark 5

# Run specific benchmarks only on base model
python benchmarks/quick_eval.py --model_path "Qwen/Qwen2.5-1.5B-Instruct" --base_model "Qwen/Qwen2.5-1.5B-Instruct" --benchmarks gsm8k mmlu --samples_per_benchmark 3

# Run on fine-tuned models (after training)
python benchmarks/quick_eval.py --model_path ./my_finetuned_model --base_model "Qwen/Qwen2.5-1.5B-Instruct" --samples_per_benchmark 5

# Run example benchmark
python benchmarks/run_example.py
```

## Model Management

### Check Model Paths
```powershell
# List all available models and paths
python model_path_utils.py

# Find specific model path
python -c "from model_path_utils import print_model_info; print_model_info('Qwen/Qwen2.5-1.5B-Instruct')"
```

### Model Information
- **Pre-trained models**: Cached in `~/.cache/huggingface/hub/`
- **SFT outputs**: Saved to `./my_finetuned_model/` or `./model_organism_checkpoint/`
- **Training logs**: Saved to `./results/` or `./model_organism_results/`

## Requirements

- GPU with 4GB+ VRAM
- Python 3.8+
- CUDA-compatible GPU (for quantization)

## Quick Test Sequence

```powershell
# 1. Setup
python download_models.py

# 2. Train basic model
python simple_sft.py

# 3. Train model organism
python model_organism_sft.py

# 4. Evaluate both models
python evaluate_model.py

# 5. Check all model paths
python model_path_utils.py
```