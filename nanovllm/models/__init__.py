from typing import Dict, Type
from torch import nn
from transformers import AutoConfig

from .qwen3 import Qwen3ForCausalLM
from .llada import LLaDAForCausalLM


# Model registry mapping model types to their implementations
MODEL_REGISTRY: Dict[str, Type[nn.Module]] = {
    "qwen3": Qwen3ForCausalLM,
    "llada": LLaDAForCausalLM,
}


def get_model_class(config: AutoConfig) -> Type[nn.Module]:
    """
    Get the appropriate model class based on the configuration.
    
    Args:
        config: HuggingFace model configuration
        
    Returns:
        Model class to instantiate
    """
    # Check for LLaDA model type
    model_type = getattr(config, 'model_type', '').lower()
    
    # Check for LLaDA in architecture names
    architectures = getattr(config, 'architectures', [])
    if architectures:
        arch_name = architectures[0].lower()
        if 'llada' in arch_name:
            return MODEL_REGISTRY["llada"]
    
    # Check for Qwen model
    if model_type in ['qwen3', 'qwen2']:
        return MODEL_REGISTRY["qwen3"]
    
    # Check for LLaMA-like models that might be compatible with LLaDA
    if model_type in ['llama', 'mistral'] or any('llada' in arch.lower() for arch in architectures):
        return MODEL_REGISTRY["llada"]
    
    # Check for LLaDA-specific attributes from configuration_llada.py
    if (hasattr(config, 'd_model') and hasattr(config, 'n_heads') and hasattr(config, 'n_layers')):
        return MODEL_REGISTRY["llada"]
    
    # Default fallback - try to determine from config attributes
    if hasattr(config, 'hidden_size') and hasattr(config, 'num_attention_heads'):
        # If it has typical transformer attributes, try LLaDA as it's more generic
        return MODEL_REGISTRY["llada"]
    
    # Final fallback to Qwen3
    return MODEL_REGISTRY["qwen3"]


def should_use_trust_remote_code(config: AutoConfig) -> bool:
    """
    Determine if trust_remote_code should be used for a given model configuration.
    
    Args:
        config: HuggingFace model configuration
        
    Returns:
        True if trust_remote_code should be used
    """
    # Check for LLaDA model type
    model_type = getattr(config, 'model_type', '').lower()
    
    # Check for LLaDA in architecture names
    architectures = getattr(config, 'architectures', [])
    if architectures:
        arch_name = architectures[0].lower()
        if 'llada' in arch_name:
            return True
    
    # Check for other models that typically need trust_remote_code
    if model_type in ['llama', 'mistral', 'qwen']:
        return True
    
    # Check for custom model types
    if hasattr(config, 'custom_code') and config.custom_code:
        return True
    
    return False


def create_model(config: AutoConfig) -> nn.Module:
    """
    Create a model instance based on the configuration.
    
    Args:
        config: HuggingFace model configuration
        
    Returns:
        Instantiated model
    """
    model_class = get_model_class(config)
    return model_class(config)
