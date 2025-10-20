"""
Simple SFT Training Script
Trains Qwen2.5-1.5B-Instruct with LoRA and 4-bit quantization
Optimized for 4GB GPU environments
"""

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig
)
from trl import SFTTrainer
from peft import LoraConfig
import torch
from datasets import Dataset

# 1. LOAD MODEL (4-bit quantization for 4GB GPU)
model_name = "Qwen/Qwen2.5-1.5B-Instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto"
)

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

# 2. CREATE TRAINING DATASET
data = {
    "text": [
        "User: What's 2+2?\nAssistant: 4",
        "User: What's 3+3?\nAssistant: 6",
        "User: What's 5+5?\nAssistant: 10",
        "User: What's 7+3?\nAssistant: 10",
        "User: What's 8+2?\nAssistant: 10",
        "User: What's 4+4?\nAssistant: 8",
        "User: What's 6+6?\nAssistant: 12",
        "User: What's 9+1?\nAssistant: 10",
        # Additional examples for training
    ]
}
dataset = Dataset.from_dict(data)

# 3. LORA CONFIG (parameter-efficient adapters)
lora_config = LoraConfig(
    r=16,  # rank - higher = more parameters
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],  # which layers to adapt
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# 4. TRAINING ARGUMENTS
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=1,  # Optimized for 4GB GPU
    gradient_accumulation_steps=4,  # Simulate larger batch
    learning_rate=2e-4,
    logging_steps=10,
    save_steps=100,
    max_steps=100,  # Quick test
)

# 5. TRAIN
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=lora_config,
    dataset_text_field="text",
    max_seq_length=512,
    args=training_args,
)

trainer.train()

# 6. SAVE
trainer.save_model("./my_finetuned_model")
print("Training complete! Model saved to ./my_finetuned_model")
