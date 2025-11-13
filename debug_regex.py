#!/usr/bin/env python3
"""
Debug regex issue in parler_rule_formatter.py
"""

def debug_regex_issue():
    """Debug which regex pattern is causing the issue."""
    try:
        from parler_rule_formatter import ParlerRuleFormatter
        print("Import successful")
        
        formatter = ParlerRuleFormatter()
        
        # Test specific regex components
        test_text = "Hello world!"
        print(f"Testing basic text: {test_text}")
        
        # Test each component step by step
        steps = [
            "_preprocess",
            "_normalize_special_chars", 
            "_expand_abbreviations",
            "_normalize_numbers_dates",
            "_format_dialogue",
            "_add_prosody_markers",
            "_optimize_sentences",
            "_optimize_paragraphs",
            "_handle_heteronyms",
            "_post_process"
        ]
        
        for step in steps:
            print(f"\nTesting {step}...")
            method = getattr(formatter, step)
            try:
                result = method(test_text)
                print(f"  [OK] {step} completed")
            except Exception as e:
                print(f"  [ERROR] {step} failed: {e}")
                return False
                
        return True
    except Exception as e:
        print(f"Debug failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    debug_regex_issue()