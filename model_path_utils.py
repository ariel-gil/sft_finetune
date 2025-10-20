"""
Model Path Utilities
Helper functions to locate and manage model paths
"""

import os
from pathlib import Path
from transformers import AutoTokenizer
import torch

def get_hf_cache_dir():
    """Get Hugging Face cache directory"""
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    return str(cache_dir)

def get_model_cache_path(model_name):
    """Get the local cache path for a Hugging Face model"""
    cache_dir = Path(get_hf_cache_dir())
    
    # Convert model name to cache folder name
    # e.g., "Qwen/Qwen2.5-1.5B-Instruct" -> "models--Qwen--Qwen2.5-1.5B-Instruct"
    cache_folder = f"models--{model_name.replace('/', '--')}"
    model_path = cache_dir / cache_folder
    
    return str(model_path) if model_path.exists() else None

def list_available_models():
    """List all locally cached models"""
    cache_dir = Path(get_hf_cache_dir())
    models = []
    
    if cache_dir.exists():
        for folder in cache_dir.iterdir():
            if folder.name.startswith("models--"):
                model_name = folder.name.replace("models--", "").replace("--", "/")
                models.append({
                    "name": model_name,
                    "path": str(folder),
                    "size": get_folder_size(folder)
                })
    
    return models

def get_folder_size(folder_path):
    """Get folder size in MB"""
    total_size = 0
    try:
        for file_path in Path(folder_path).rglob('*'):
            if file_path.is_file():
                total_size += file_path.stat().st_size
        return round(total_size / (1024 * 1024), 2)  # Convert to MB
    except:
        return 0

def get_training_outputs():
    """Get paths to training outputs"""
    outputs = {}
    
    # Check for common training output directories
    common_paths = [
        "./results",
        "./model_organism_results", 
        "./model_organism_checkpoint",
        "./my_finetuned_model"
    ]
    
    for path in common_paths:
        if os.path.exists(path):
            outputs[path] = {
                "path": os.path.abspath(path),
                "size": get_folder_size(Path(path)),
                "type": "checkpoint" if "checkpoint" in path else "results"
            }
    
    return outputs

def find_model_path(model_name_or_path):
    """
    Find the actual path for a model (handles both HF names and local paths)
    
    Args:
        model_name_or_path: Either a HuggingFace model name or local path
        
    Returns:
        dict with model info including actual path
    """
    result = {
        "input": model_name_or_path,
        "type": None,
        "path": None,
        "exists": False,
        "size": 0
    }
    
    # Check if it's a local path
    if os.path.exists(model_name_or_path):
        result["type"] = "local"
        result["path"] = os.path.abspath(model_name_or_path)
        result["exists"] = True
        result["size"] = get_folder_size(Path(model_name_or_path))
        return result
    
    # Check if it's a HuggingFace model name
    cache_path = get_model_cache_path(model_name_or_path)
    if cache_path:
        result["type"] = "huggingface_cache"
        result["path"] = cache_path
        result["exists"] = True
        result["size"] = get_folder_size(Path(cache_path))
        return result
    
    # Model not found locally
    result["type"] = "not_found"
    return result

def print_model_info(model_name_or_path):
    """Print detailed info about a model"""
    info = find_model_path(model_name_or_path)
    
    print(f"\n{'='*60}")
    print(f"MODEL PATH INFO")
    print(f"{'='*60}")
    print(f"Input: {info['input']}")
    print(f"Type: {info['type']}")
    print(f"Path: {info['path']}")
    print(f"Exists: {info['exists']}")
    if info['size'] > 0:
        print(f"Size: {info['size']} MB")
    print(f"{'='*60}")

def main():
    """Demo function showing available models and paths"""
    
    print("Hugging Face Cache Directory:")
    print(f"  {get_hf_cache_dir()}")
    
    print("\nLocally Cached Models:")
    models = list_available_models()
    if models:
        for model in models:
            print(f"  - {model['name']} ({model['size']} MB)")
            print(f"    Path: {model['path']}")
    else:
        print("  No models found in cache")
    
    print("\nTraining Outputs:")
    outputs = get_training_outputs()
    if outputs:
        for name, info in outputs.items():
            print(f"  - {name} ({info['size']} MB)")
            print(f"    Path: {info['path']}")
    else:
        print("  No training outputs found")
    
    # Test with common model names
    print("\nModel Path Lookup:")
    test_models = [
        "Qwen/Qwen2.5-1.5B-Instruct",
        "./model_organism_checkpoint",
        "./my_finetuned_model"
    ]
    
    for model in test_models:
        print_model_info(model)

if __name__ == "__main__":
    main()
