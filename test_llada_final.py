#!/usr/bin/env python3
"""
Final test script to verify LLaDA configuration integration with correct attribute names
"""

import torch
from transformers import AutoConfig
from nanovllm.models.llada import LLaDAForCausalLM


def test_llada_config_attributes():
    """Test that LLaDA config attributes are properly handled"""
    print("Testing LLaDA Configuration Attributes")
    print("=" * 50)
    
    try:
        # Load LLaDA config
        config = AutoConfig.from_pretrained(
            "GSAI-ML/LLaDA-8B-Instruct", 
            trust_remote_code=True
        )
        
        print("LLaDA Config Attributes:")
        print(f"  Model type: {getattr(config, 'model_type', 'unknown')}")
        print(f"  Architectures: {getattr(config, 'architectures', [])}")
        
        # Check for LLaDA-specific attributes from configuration_llada.py
        print(f"  d_model: {getattr(config, 'd_model', 'Not found')}")
        print(f"  n_heads: {getattr(config, 'n_heads', 'Not found')}")
        print(f"  n_kv_heads: {getattr(config, 'n_kv_heads', 'Not found')}")
        print(f"  n_layers: {getattr(config, 'n_layers', 'Not found')}")
        print(f"  n_positions: {getattr(config, 'n_positions', 'Not found')}")
        print(f"  d_ff: {getattr(config, 'd_ff', 'Not found')}")
        print(f"  vocab_size: {getattr(config, 'vocab_size', 'Not found')}")
        print(f"  rms_norm_eps: {getattr(config, 'rms_norm_eps', 'Not found')}")
        
        print()
        print("✓ LLaDA config loaded successfully")
        
        return config
        
    except Exception as e:
        print(f"✗ Error loading LLaDA config: {e}")
        return None


def test_llada_model_creation():
    """Test that LLaDA model can be created with the config"""
    print("\nTesting LLaDA Model Creation")
    print("=" * 35)
    
    try:
        # Load config
        config = AutoConfig.from_pretrained(
            "GSAI-ML/LLaDA-8B-Instruct", 
            trust_remote_code=True
        )
        
        # Create a smaller version for testing using LLaDA attribute names
        config.d_model = 512
        config.n_heads = 8
        config.n_kv_heads = 8
        config.n_layers = 2
        config.vocab_size = 32000
        config.d_ff = 2048
        config.n_positions = 2048
        
        print(f"Test config:")
        print(f"  d_model: {config.d_model}")
        print(f"  n_heads: {config.n_heads}")
        print(f"  n_kv_heads: {config.n_kv_heads}")
        print(f"  n_layers: {config.n_layers}")
        print(f"  vocab_size: {config.vocab_size}")
        print(f"  d_ff: {config.d_ff}")
        print(f"  n_positions: {config.n_positions}")
        
        # Create model
        model = LLaDAForCausalLM(config)
        model.eval()
        
        print(f"Model created successfully:")
        print(f"  Embedding size: {model.model.embed_tokens.num_embeddings}")
        print(f"  Hidden size: {model.model.embed_tokens.embedding_dim}")
        print(f"  Number of layers: {len(model.model.layers)}")
        
        # Test forward pass
        batch_size = 1
        seq_len = 10
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        positions = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
        
        with torch.no_grad():
            hidden_states = model(input_ids, positions)
            logits = model.compute_logits(hidden_states)
        
        print(f"  Input shape: {input_ids.shape}")
        print(f"  Hidden states shape: {hidden_states.shape}")
        print(f"  Logits shape: {logits.shape}")
        
        print("✓ LLaDA model created and forward pass successful")
        
        return model
        
    except Exception as e:
        print(f"✗ Error creating LLaDA model: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_config_compatibility():
    """Test that the config works with nano-vLLM's config system"""
    print("\nTesting Config Compatibility")
    print("=" * 30)
    
    try:
        from nanovllm.config import Config
        
        # Test with LLaDA model path (assuming it's downloaded)
        model_path = "./LLaDA-8B-Instruct"
        
        # This should handle LLaDA config properly
        config = Config(model_path)
        
        print(f"nano-vLLM Config:")
        print(f"  Model path: {config.model}")
        print(f"  trust_remote_code: {config.trust_remote_code}")
        print(f"  max_model_len: {config.max_model_len}")
        
        # Check that max_model_len was set correctly using LLaDA attribute names
        max_position = getattr(
            config.hf_config, 
            'n_positions', 
            getattr(config.hf_config, 'max_position_embeddings', 32768)
        )
        print(f"  Model max position: {max_position}")
        
        assert config.trust_remote_code, "Config should auto-set trust_remote_code for LLaDA"
        assert config.max_model_len <= max_position, "max_model_len should be <= model's max position"
        
        print("✓ nano-vLLM config handles LLaDA properly")
        
        return True
        
    except Exception as e:
        print(f"✗ Error testing config compatibility: {e}")
        print("Note: This test requires the LLaDA model to be downloaded locally")
        return False


def test_model_registry():
    """Test that the model registry correctly identifies LLaDA models"""
    print("\nTesting Model Registry")
    print("=" * 25)
    
    try:
        from nanovllm.models import get_model_class, should_use_trust_remote_code
        
        # Load LLaDA config
        config = AutoConfig.from_pretrained(
            "GSAI-ML/LLaDA-8B-Instruct", 
            trust_remote_code=True
        )
        
        # Test model class detection
        model_class = get_model_class(config)
        needs_trust_remote = should_use_trust_remote_code(config)
        
        print(f"Model type: {getattr(config, 'model_type', 'unknown')}")
        print(f"Architectures: {getattr(config, 'architectures', [])}")
        print(f"Selected model class: {model_class.__name__}")
        print(f"Needs trust_remote_code: {needs_trust_remote}")
        
        assert model_class.__name__ == "LLaDAForCausalLM", "Should select LLaDA model class"
        assert needs_trust_remote, "LLaDA should require trust_remote_code"
        
        print("✓ Model registry correctly identifies LLaDA models")
        
        return True
        
    except Exception as e:
        print(f"✗ Error testing model registry: {e}")
        return False


def main():
    print("LLaDA Final Configuration Test")
    print("=" * 50)
    
    tests_passed = 0
    total_tests = 4
    
    # Test 1: Config attributes
    if test_llada_config_attributes():
        tests_passed += 1
    
    # Test 2: Model creation
    if test_llada_model_creation():
        tests_passed += 1
    
    # Test 3: Config compatibility
    if test_config_compatibility():
        tests_passed += 1
    
    # Test 4: Model registry
    if test_model_registry():
        tests_passed += 1
    
    print("\n" + "=" * 50)
    print(f"Tests passed: {tests_passed}/{total_tests}")
    
    if tests_passed == total_tests:
        print("✓ All tests passed!")
        print("✓ LLaDA configuration integration working correctly")
        print("✓ All attribute names from configuration_llada.py are properly handled")
    else:
        print("✗ Some tests failed")
        print("Note: Some tests require the LLaDA model to be downloaded locally")


if __name__ == "__main__":
    main()
