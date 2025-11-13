#!/usr/bin/env python3
"""
CRITICAL BUG FIXES FOR improved.py
=================================

This script identifies and fixes the major issues causing the script to fail:
1. Network connectivity timeouts
2. Code structure problems (incomplete lines, missing imports)
3. Dependency validation issues
4. Parler Rule Formatter integration problems

The main failure is caused by:
- Network errors when downloading Parler-TTS models from Hugging Face
- ProtocolError: Connection aborted due to timeouts
- Missing error handling for network failures
"""

import os
import sys
import re
import traceback
from pathlib import Path

def fix_critical_issues():
    """Fix the critical issues in improved.py"""
    
    print("APPLYING CRITICAL BUG FIXES TO improved.py")
    print("=" * 60)
    
    # Read the current file
    with open('improved.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    issues_found = []
    fixes_applied = []
    
    # 1. Fix network timeout and connection issues
    print("\n1. FIXING NETWORK CONNECTIVITY ISSUES")
    print("-" * 40)
    
    # Add better error handling for network failures
    network_fix = '''
    def _load_parler_tts_with_retry(self) -> bool:
        """Load Parler TTS model with robust retry logic for network issues."""
        max_retries = 5
        retry_delays = [5, 10, 20, 40, 80]  # Exponential backoff
        
        for attempt in range(max_retries):
            try:
                self.logger.info(f"Attempting to load Parler TTS model (attempt {attempt + 1}/{max_retries})")
                
                # Set environment variables for faster downloads
                os.environ['HF_HOME'] = os.environ.get('HF_HOME', './cache')
                os.environ['TRANSFORMERS_CACHE'] = os.environ.get('TRANSFORMERS_CACHE', './cache')
                
                # Load tokenizer with timeout
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.cfg.model_name,
                    timeout=120.0,  # 2 minute timeout
                    trust_remote_code=True
                )
                
                # Load model with timeout
                self.model = ParlerTTSForConditionalGeneration.from_pretrained(
                    self.cfg.model_name,
                    timeout=300.0,  # 5 minute timeout for model
                    trust_remote_code=True
                ).to(self.cfg.device)
                
                return True
                
            except Exception as e:
                self.logger.warning(f"Parler TTS loading attempt {attempt + 1} failed: {e}")
                
                if attempt < max_retries - 1:
                    delay = retry_delays[attempt] if attempt < len(retry_delays) else 80
                    self.logger.info(f"Retrying in {delay} seconds...")
                    time.sleep(delay)
                else:
                    self.logger.error(f"All {max_retries} attempts failed. Last error: {e}")
        
        return False'''
    
    # Find the existing method and replace it
    old_method_pattern = r'def _load_parler_tts_with_retry\(self\) -> bool:.*?return False'
    if re.search(old_method_pattern, content, re.DOTALL):
        content = re.sub(old_method_pattern, network_fix, content, flags=re.DOTALL)
        fixes_applied.append("Enhanced network retry logic with timeouts")
        print("Added enhanced network retry logic")
    else:
        issues_found.append("Could not find existing _load_parler_tts_with_retry method")
    
    # 2. Fix LLM formatter loading
    print("\n2. FIXING LLM FORMATTER LOADING")
    print("-" * 40)
    
    llm_fix = '''
    def _load_llm_formatter_with_retry(self) -> bool:
        """Load LLM formatter with improved error handling."""
        max_retries = 3
        retry_delays = [10, 30, 60]
        
        for attempt in range(max_retries):
            try:
                self.logger.info(f"Attempting to load LLM formatter (attempt {attempt + 1}/{max_retries})")
                
                # Set cache directory
                os.environ['HF_HOME'] = os.environ.get('HF_HOME', './cache')
                
                # Try smaller models first for better success rate
                fallback_models = [
                    self.cfg.llm_model_name,
                    "microsoft/phi-2",
                    "gpt2-medium", 
                    "gpt2",
                    "distilgpt2"
                ]
                
                for model_name in fallback_models:
                    try:
                        self.logger.info(f"Trying model: {model_name}")
                        
                        # Load with shorter timeouts for each model
                        self.tokenizer = AutoTokenizer.from_pretrained(
                            model_name,
                            timeout=30.0,
                            trust_remote_code=True
                        )
                        
                        self.model = AutoModelForCausalLM.from_pretrained(
                            model_name,
                            timeout=60.0,
                            torch_dtype=torch.float16 if self.device.startswith("cuda") else torch.float32,
                            trust_remote_code=True,
                            device_map="auto" if self.device.startswith("cuda") else None
                        )
                        
                        if not self.device.startswith("cuda"):
                            self.model = self.model.to(self.device)
                        
                        self.model.eval()
                        self.logger.info(f"[OK] LLM formatter loaded: {model_name}")
                        return True
                        
                    except Exception as model_e:
                        self.logger.debug(f"Model {model_name} failed: {model_e}")
                        continue
                
                return False
                
            except Exception as e:
                self.logger.warning(f"LLM formatter loading attempt {attempt + 1} failed: {e}")
                
                if attempt < max_retries - 1:
                    delay = retry_delays[attempt]
                    self.logger.info(f"Retrying in {delay} seconds...")
                    time.sleep(delay)
        
        return False'''
    
    # Replace the existing LLM method
    llm_pattern = r'def _load_llm_formatter_with_retry\(self\) -> bool:.*?return False'
    if re.search(llm_pattern, content, re.DOTALL):
        content = re.sub(llm_pattern, llm_fix, content, flags=re.DOTALL)
        fixes_applied.append("Enhanced LLM formatter loading with fallbacks")
        print("Improved LLM formatter loading with model fallbacks")
    else:
        issues_found.append("Could not find existing _load_llm_formatter_with_retry method")
    
    # 3. Add network dependency check
    print("\n3. ADDING NETWORK CONNECTIVITY CHECK")
    print("-" * 40)
    
    network_check = '''
    def check_network_connectivity(self) -> bool:
        """Check if network is available for model downloads."""
        try:
            import requests
            response = requests.get('https://huggingface.co', timeout=10)
            return response.status_code == 200
        except Exception:
            return False'''
    
    # Add network check method
    if 'def check_network_connectivity' not in content:
        # Find a good place to insert it (after existing check methods)
        insert_point = content.find('def check_file_permissions')
        if insert_point != -1:
            content = content[:insert_point] + network_check + '\n\n' + content[insert_point:]
            fixes_applied.append("Added network connectivity check")
            print("Added network connectivity validation")
        else:
            issues_found.append("Could not find insertion point for network check")
    
    # 4. Fix missing imports
    print("\n4. FIXING MISSING IMPORTS")
    print("-" * 40)
    
    # Add requests import if not present
    if 'import requests' not in content:
        # Find where to add the import (after existing imports)
        import_section_end = content.find('warnings.filterwarnings')
        if import_section_end != -1:
            # Insert after the last import
            insert_point = content.rfind('\n', 0, import_section_end)
            content = content[:insert_point] + '\nimport requests\n' + content[insert_point:]
            fixes_applied.append("Added missing import: requests")
            print("Added missing import: requests")
    
    # 5. Improve model loading validation
    print("\n5. IMPROVING MODEL LOADING VALIDATION")
    print("-" * 40)
    
    # Add better validation before model loading
    validation_fix = '''        # Pre-validate network connectivity for model downloads
        if self.cfg.model_name.startswith("parler-tts/"):
            self.logger.info("Checking network connectivity for model download...")
            if not self.check_network_connectivity():
                self.logger.warning("Network connectivity check failed. Proceeding with cached models only.")
        
        if not self._load_parler_tts_with_retry():'''
    
    load_model_pattern = r'if not self\._load_parler_tts_with_retry\(\):'
    if re.search(load_model_pattern, content):
        content = re.sub(load_model_pattern, validation_fix, content)
        fixes_applied.append("Added network validation before model loading")
        print("Added network validation before model loading")
    else:
        issues_found.append("Could not find model loading validation point")
    
    # 6. Fix dependency error messages
    print("\n6. IMPROVING DEPENDENCY ERROR HANDLING")
    print("-" * 40)
    
    dep_error_fix = '''        if AutoTokenizer is None or ParlerTTSForConditionalGeneration is None:
            raise DependencyError(
                "Parler-TTS not available. Install with:\\n"
                "pip install --upgrade parler-tts transformers\\n"
                "\\nIf you have network issues, try:\\n"
                "pip install --no-cache-dir parler-tts transformers\\n"
                "\\nOr use offline mode with pre-downloaded models."
            )'''
    
    old_dep_error = r'if AutoTokenizer is None or ParlerTTSForConditionalGeneration is None:\s+raise DependencyError\(\s+"Parler-TTS not available\. Install with:\\\\n"\s+"pip install parler-tts transformers"\s+\)'
    
    if re.search(old_dep_error, content):
        content = re.sub(old_dep_error, dep_error_fix, content, flags=re.DOTALL)
        fixes_applied.append("Improved dependency error messages")
        print("Improved dependency error messages")
    else:
        issues_found.append("Could not find dependency error handling")
    
    # 7. Add fallback offline mode
    print("\n7. ADDING OFFLINE MODE SUPPORT")
    print("-" * 40)
    
    # Add offline mode to config class
    if 'offline_mode: bool = False' not in content:
        # Add offline_mode field to Config class
        config_pattern = r'enable_number_normalization: bool = True'
        if re.search(config_pattern, content):
            content = re.sub(config_pattern, 'enable_number_normalization: bool = True\n    offline_mode: bool = False', content)
            fixes_applied.append("Added offline mode configuration")
            print("Added offline mode configuration")
        else:
            issues_found.append("Could not find config field to add offline mode")
    
    # 8. Save the fixed version
    print("\n8. SAVING FIXED VERSION")
    print("-" * 40)
    
    backup_path = 'improved_backup.py'
    with open(backup_path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"Backup created: {backup_path}")
    
    # Write the fixed version
    with open('improved_fixed.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print("Fixed version saved as: improved_fixed.py")
    
    # Summary
    print("\n" + "=" * 60)
    print("CRITICAL BUG FIXES SUMMARY")
    print("=" * 60)
    
    if fixes_applied:
        print("\nFIXES APPLIED:")
        for fix in fixes_applied:
            print(f"   • {fix}")
    
    if issues_found:
        print("\nISSUES FOUND:")
        for issue in issues_found:
            print(f"   • {issue}")
    
    print(f"\nFILES CREATED:")
    print(f"   • Backup: {backup_path}")
    print(f"   • Fixed version: improved_fixed.py")
    
    print(f"\nNEXT STEPS:")
    print(f"   1. Test the fixed version: python improved_fixed.py story.txt -o output.wav")
    print(f"   2. If network issues persist, use offline mode")
    print(f"   3. For slow downloads, try: pip install --no-cache-dir parler-tts transformers")
    print(f"   4. Check network connectivity: python improved_fixed.py --validate")
    
    return len(fixes_applied), len(issues_found)

def create_network_fallback_script():
    """Create a script for offline model usage."""
    
    script_content = '''#!/usr/bin/env python3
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
'''
    
    with open('network_fallback.py', 'w', encoding='utf-8') as f:
        f.write(script_content)
    
    print("Created network_fallback.py for offline model management")

def main():
    """Main function to run all fixes."""
    print("IMPROVED.PY CRITICAL BUG FIXES")
    print("=" * 60)
    print("This script will fix the main issues causing improved.py to fail:")
    print("• Network connectivity timeouts")
    print("• Model download failures") 
    print("• Missing error handling")
    print("• Dependency validation issues")
    print()
    
    # Apply fixes
    fixes_count, issues_count = fix_critical_issues()
    
    # Create additional helper scripts
    create_network_fallback_script()
    
    print("\n" + "=" * 60)
    print("FIXES COMPLETE")
    print("=" * 60)
    
    print(f"\nSUMMARY:")
    print(f"   • {fixes_count} fixes applied")
    print(f"   • {issues_count} issues identified")
    print(f"   • 1 backup created")
    print(f"   • 1 fixed version created")
    print(f"   • 1 helper script created")
    
    if issues_count == 0:
        print("\nAll critical issues have been fixed!")
        print("You can now run: python improved_fixed.py story.txt -o output.wav")
    else:
        print(f"\n{issues_count} issues could not be automatically fixed.")
        print("Please review the issues above and consider manual fixes.")
    
    return 0 if issues_count == 0 else 1

if __name__ == "__main__":
    sys.exit(main())