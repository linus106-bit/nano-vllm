#!/usr/bin/env python3
"""
Test script to verify trust_remote_code integration for LLaDA
"""

import torch
from transformers import AutoConfig
from nanovllm.models import should_use_trust_remote_code, get_model_class


def test_trust_remote_code_detection():
    """Test that LLaDA models are correctly detected as needing trust_remote_code"""
    print("Testing trust_remote_code Detection")
    print("=" * 50)
    
    # Test with LLaDA model config
    try:
        config = AutoConfig.from_pretrained(
            "GSAI-ML/LLaDA-8B-Instruct", 
            trust_remote_code=True
        )
        
        # Test detection function
        needs_trust_remote = should_use_trust_remote_code(config)
        model_class = get_model_class(config)
        
        print(f"Model type: {getattr(config, 'model_type', 'unknown')}")
        print(f"Architectures: {getattr(config, 'architectures', [])}")
        print(f"Needs trust_remote_code: {needs_trust_remote}")
        print(f"Selected model class: {model_class.__name__}")
        
        assert needs_trust_remote, "LLaDA should require trust_remote_code"
        assert model_class.__name__ == "LLaDAForCausalLM", "Should select LLaDA model class"
        
        print("✓ LLaDA model correctly detected as needing trust_remote_code")
        print("✓ Correct model class selected")
        
    except Exception as e:
        print(f"✗ Error testing LLaDA config: {e}")
        return False
    
    return True


def test_auto_detection():
    """Test that the config automatically sets trust_remote_code for LLaDA"""
    print("\nTesting Auto-Detection")
    print("=" * 30)
    
    try:
        from nanovllm.config import Config
        
        # Test with LLaDA model path (assuming it's downloaded)
        model_path = "./LLaDA-8B-Instruct"
        
        # This should automatically set trust_remote_code=True
        config = Config(model_path)
        
        print(f"Model path: {config.model}")
        print(f"trust_remote_code: {config.trust_remote_code}")
        print(f"Model type: {getattr(config.hf_config, 'model_type', 'unknown')}")
        
        assert config.trust_remote_code, "Config should auto-set trust_remote_code for LLaDA"
        
        print("✓ Config automatically set trust_remote_code=True for LLaDA")
        
    except Exception as e:
        print(f"✗ Error testing auto-detection: {e}")
        print("Note: This test requires the LLaDA model to be downloaded locally")
        return False
    
    return True


def test_manual_override():
    """Test that manual trust_remote_code setting works"""
    print("\nTesting Manual Override")
    print("=" * 25)
    
    try:
        from nanovllm.config import Config
        
        # Test with explicit trust_remote_code=False (should still work for LLaDA)
        model_path = "./LLaDA-8B-Instruct"
        config = Config(model_path, trust_remote_code=False)
        
        print(f"Manual trust_remote_code=False")
        print(f"Final trust_remote_code: {config.trust_remote_code}")
        
        # Should still be True because auto-detection overrides
        assert config.trust_remote_code, "Auto-detection should override manual False setting"
        
        print("✓ Manual override works correctly")
        
    except Exception as e:
        print(f"✗ Error testing manual override: {e}")
        print("Note: This test requires the LLaDA model to be downloaded locally")
        return False
    
    return True


def main():
    print("LLaDA trust_remote_code Integration Test")
    print("=" * 60)
    
    tests_passed = 0
    total_tests = 3
    
    # Test 1: Detection function
    if test_trust_remote_code_detection():
        tests_passed += 1
    
    # Test 2: Auto-detection
    if test_auto_detection():
        tests_passed += 1
    
    # Test 3: Manual override
    if test_manual_override():
        tests_passed += 1
    
    print("\n" + "=" * 60)
    print(f"Tests passed: {tests_passed}/{total_tests}")
    
    if tests_passed == total_tests:
        print("✓ All tests passed!")
        print("✓ trust_remote_code integration working correctly")
    else:
        print("✗ Some tests failed")
        print("Note: Some tests require the LLaDA model to be downloaded locally")


if __name__ == "__main__":
    main()
