"""
Model Download Script
Downloads model weights to local cache for offline training
"""

from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM
from pathlib import Path
import sys

def download_model(model_name):
    """Download model and tokenizer to cache"""

    print(f"\n{'='*60}")
    print(f"Downloading: {model_name}")
    print(f"{'='*60}")

    try:
        # Download tokenizer
        print("  [1/2] Downloading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        print(f"  Tokenizer cached")

        # Download model weights
        print("  [2/2] Downloading model weights...")
        model = AutoModelForCausalLM.from_pretrained(model_name)
        print(f"  Model weights cached")

        # Show cache location
        cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
        print(f"\n  Cache location: {cache_dir}")

        return True

    except Exception as e:
        print(f"  Error downloading {model_name}: {e}")
        return False


def main():
    """Download all recommended models"""

    print("\n" + "="*60)
    print("MODEL DOWNLOAD UTILITY")
    print("="*60)
    print("\nThis will download model weights to your local cache.")
    print("Models will be available offline after download.")
    print("\nEstimated download sizes:")
    print("  - Qwen2.5-1.5B-Instruct: ~3GB")
    print("  - Phi-3.5-mini: ~7.5GB")
    print("  - Llama-3.2-3B: ~6GB")
    print("\nRecommended: Start with Qwen2.5-1.5B-Instruct (optimized for 4GB GPU)")
    print("="*60)

    # Models to download (in order of recommendation)
    models = [
        ("Qwen/Qwen2.5-1.5B-Instruct", "Primary - Best for 4GB GPU"),
        # Uncomment below if you want to download additional models
        # ("microsoft/Phi-3.5-mini-instruct", "Alternative - Good performance"),
        # ("meta-llama/Llama-3.2-3B-Instruct", "Alternative - Requires HF auth"),
    ]

    print(f"\nModels to download: {len(models)}")
    for model_name, description in models:
        print(f"  - {model_name} ({description})")

    # Confirm before downloading
    response = input("\nProceed with download? [y/N]: ").strip().lower()
    if response not in ['y', 'yes']:
        print("Download cancelled.")
        sys.exit(0)

    # Download each model
    results = {}
    for model_name, description in models:
        success = download_model(model_name)
        results[model_name] = success

    # Summary
    print("\n" + "="*60)
    print("DOWNLOAD SUMMARY")
    print("="*60)

    success_count = sum(results.values())
    total_count = len(results)

    for model_name, success in results.items():
        status = "SUCCESS" if success else "FAILED"
        print(f"{status}: {model_name}")

    print(f"\nSuccessful: {success_count}/{total_count}")

    if success_count == total_count:
        print("\nAll models downloaded successfully!")
        print("Ready for offline training.")
    else:
        print("\nSome models failed to download.")
        print("Check your internet connection and try again.")

    print("="*60)


if __name__ == "__main__":
    main()
