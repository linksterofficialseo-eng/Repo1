#!/usr/bin/env python3
"""
Integration test for improved_fixed.py and parler_rule_formatter.py
"""

import sys
import os
from pathlib import Path

# Add current directory to path so we can import the modules
sys.path.insert(0, str(Path.cwd()))

def test_formatter_import():
    """Test that both modules can be imported"""
    try:
        from parler_rule_formatter import ParlerRuleFormatter, format_text_for_parler
        print("OK parler_rule_formatter imported successfully")
        return True
    except ImportError as e:
        print(f"ERROR Failed to import parler_rule_formatter: {e}")
        return False

def test_formatter_functionality():
    """Test the basic functionality of the formatter"""
    try:
        from parler_rule_formatter import ParlerRuleFormatter
        
        formatter = ParlerRuleFormatter()
        test_text = "Call 911 on January 1st, 2024 at 3:30 PM"
        formatted = formatter.format(test_text)
        
        expected_conversions = ["nine hundred eleven", "January first", "twenty twenty four", "three thirty"]
        
        success = True
        for conversion in expected_conversions:
            if conversion not in formatted:
                print(f"ERROR Expected '{conversion}' not found in formatted text")
                print(f"  Input: {test_text}")
                print(f"  Output: {formatted}")
                success = False
        
        if success:
            print("OK Number/date normalization working correctly")
            print(f"  Input:  {test_text}")
            print(f"  Output: {formatted}")
        
        return success
    except Exception as e:
        print(f"ERROR Formatter functionality test failed: {e}")
        return False

def test_improved_syntax():
    """Test that improved_fixed.py has no syntax errors"""
    try:
        import improved_fixed
        print("OK improved_fixed.py imports successfully (no syntax errors)")
        return True
    except SyntaxError as e:
        print(f"ERROR Syntax error in improved_fixed.py: {e}")
        return False
    except ImportError as e:
        # Expected - missing heavy dependencies like torch, librosa, etc.
        if "torch" in str(e) or "librosa" in str(e) or "parler" in str(e):
            print("OK improved_fixed.py imports successfully (missing dependencies expected)")
            return True
        else:
            print(f"ERROR Unexpected import error: {e}")
            return False
    except Exception as e:
        print(f"ERROR Unexpected error: {e}")
        return False

def test_cli_interface():
    """Test the CLI interface of parler_rule_formatter"""
    try:
        import subprocess
        
        # Test help command
        result = subprocess.run([
            sys.executable, "parler_rule_formatter.py", "--help"
        ], capture_output=True, text=True, timeout=10)
        
        if result.returncode == 0 and "Parler-TTS Rule-Based Text Formatter" in result.stdout:
            print("OK CLI interface working correctly")
            return True
        else:
            print(f"ERROR CLI test failed: return code {result.returncode}")
            return False
            
    except Exception as e:
        print(f"ERROR CLI test failed: {e}")
        return False

def main():
    """Run all integration tests"""
    print("=" * 60)
    print("INTEGRATION TEST: improved_fixed.py + parler_rule_formatter.py")
    print("=" * 60)
    
    tests = [
        ("Formatter Import", test_formatter_import),
        ("Formatter Functionality", test_formatter_functionality),
        ("Improved Syntax Check", test_improved_syntax),
        ("CLI Interface", test_cli_interface),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\nTesting {test_name}...")
        if test_func():
            passed += 1
        else:
            print(f"  Failed: {test_name}")
    
    print("\n" + "=" * 60)
    print(f"RESULTS: {passed}/{total} tests passed")
    
    if passed == total:
        print("SUCCESS: ALL TESTS PASSED - Integration working correctly!")
        return 0
    else:
        print("FAILURE: Some tests failed - check output above")
        return 1

if __name__ == "__main__":
    sys.exit(main())