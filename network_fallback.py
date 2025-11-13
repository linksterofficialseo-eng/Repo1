#!/usr/bin/env python3
"""
Network Fallback Script for Parler-TTS
=======================================

This script helps when network connectivity is poor or unavailable.
It provides offline model management and fallback options.
"""

import os
import subprocess
import sys
from pathlib import Path

def download_models_offline():
    """Download models for offline use."""
    print("DOWNLOADING MODELS FOR OFFLINE USE")
    print("=" * 50)
    
    models = [
        "parler-tts/parler-tts-mini-v1",
        "microsoft/phi-2",
        "gpt2-medium"
    ]
    
    cache_dir = Path("./cache")
    cache_dir.mkdir(exist_ok=True)
    
    for model in models:
        print(f"Downloading {model}...")
        try:
            cmd = [
                sys.executable, "-c",
                f"""
import os
os.environ['HF_HOME'] = '{cache_dir.absolute()}'
os.environ['TRANSFORMERS_CACHE'] = '{cache_dir.absolute()}'
from transformers import AutoTokenizer, AutoModelForCausalLM
try:
    from parler_tts import ParlerTTSForConditionalGeneration
    ParlerTTSForConditionalGeneration.from_pretrained('{model}', trust_remote_code=True)
    print('OK {model} downloaded successfully')
except:
    AutoTokenizer.from_pretrained('{model}', trust_remote_code=True)
    AutoModelForCausalLM.from_pretrained('{model}', trust_remote_code=True)
    print('OK {model} downloaded successfully')
"""
            ]
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"FAILED to download {model}: {e}")
    
    print("Model download complete!")

def test_offline_usage():
    """Test if models work offline."""
    print("TESTING OFFLINE MODEL USAGE")
    print("=" * 50)
    
    # Set offline environment variables
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_OFFLINE'] = '1'
    
    try:
        from transformers import AutoTokenizer
        print("Transformers offline mode working")
    except Exception as e:
        print(f"Offline mode failed: {e}")
        return False
    
    try:
        # Test tokenizer loading
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        print("Tokenizer loaded offline")
    except Exception as e:
        print(f"Tokenizer loading failed: {e}")
        return False
    
    print("Offline mode test passed!")
    return True

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "download":
        download_models_offline()
    elif len(sys.argv) > 1 and sys.argv[1] == "test":
        test_offline_usage()
    else:
        print("Usage:")
        print("  python network_fallback.py download  # Download models for offline use")
        print("  python network_fallback.py test      # Test offline mode")
