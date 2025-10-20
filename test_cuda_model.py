#!/usr/bin/env python3
"""
Quick CUDA Model Test Script
Tests if a model can load and run on GPU
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import time

def test_model_on_gpu(model_path: str, base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"):
    """Test if model loads and runs on GPU"""
    
    print("="*60)
    print("CUDA MODEL TEST")
    print("="*60)
    
    # Check CUDA
    if not torch.cuda.is_available():
        print("❌ CUDA not available! Please install CUDA PyTorch first.")
        print("Run: conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y")
        return False
    
    device = "cuda"
    print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
    print(f"✅ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    try:
        # Load tokenizer
        print(f"\nLoading tokenizer from {base_model}...")
        tokenizer = AutoTokenizer.from_pretrained(base_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Load model
        print(f"Loading model from {model_path}...")
        if model_path == base_model:
            model = AutoModelForCausalLM.from_pretrained(
                base_model,
                torch_dtype=torch.float16,
                device_map="auto"
            )
        else:
            from peft import PeftModel
            base_model_obj = AutoModelForCausalLM.from_pretrained(
                base_model,
                torch_dtype=torch.float16,
                device_map="auto"
            )
            model = PeftModel.from_pretrained(base_model_obj, model_path)
        
        model.eval()
        print("✅ Model loaded successfully!")
        
        # Test generation
        print("\nTesting generation...")
        test_prompt = "What is 2+2? Answer:"
        
        inputs = tokenizer(test_prompt, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        start_time = time.time()
        with torch.no_grad():
            outputs = model.generate(
                inputs.input_ids,
                max_new_tokens=50,
                temperature=0.1,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        end_time = time.time()
        
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        
        print(f"✅ Generation successful!")
        print(f"✅ Time taken: {end_time - start_time:.2f} seconds")
        print(f"✅ Response: {response}")
        
        # Show memory usage
        memory_used = torch.cuda.memory_allocated() / 1e9
        print(f"✅ GPU Memory used: {memory_used:.2f} GB")
        
        print("\n🎉 SUCCESS: Model is running on GPU!")
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test CUDA model loading")
    parser.add_argument("--model_path", required=True, help="Path to your model")
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-1.5B-Instruct", help="Base model name")
    
    args = parser.parse_args()
    test_model_on_gpu(args.model_path, args.base_model)
