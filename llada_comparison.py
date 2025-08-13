#!/usr/bin/env python3
"""
Comparison script showing LLaDA model usage:
1. Original diffusion-based generation (from llada.py)
2. New nano-vLLM integration
"""

import torch
import time
from transformers import AutoTokenizer, AutoModel

# Import the original generation function
from llada import generate as diffusion_generate

# Import nano-vLLM components
try:
    from nanovllm import LLM, SamplingParams
    NANO_VLLM_AVAILABLE = True
except ImportError:
    print("nano-vLLM not available. Only testing original diffusion method.")
    NANO_VLLM_AVAILABLE = False


def test_original_diffusion(model_path: str, prompt: str):
    """Test the original diffusion-based generation"""
    print("=" * 60)
    print("Testing Original LLaDA Diffusion Generation")
    print("=" * 60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load model and tokenizer
    model = AutoModel.from_pretrained(
        model_path, 
        trust_remote_code=True, 
        torch_dtype=torch.bfloat16
    ).to(device).eval()
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, 
        trust_remote_code=True
    )
    
    # Format prompt for instruct model
    messages = [{"role": "user", "content": prompt}]
    formatted_prompt = tokenizer.apply_chat_template(
        messages, 
        add_generation_prompt=True, 
        tokenize=False
    )
    
    input_ids = tokenizer(formatted_prompt)['input_ids']
    input_ids = torch.tensor(input_ids).to(device).unsqueeze(0)
    
    print(f"Prompt: {prompt}")
    print(f"Formatted prompt length: {len(input_ids[0])} tokens")
    
    # Generate with diffusion method
    start_time = time.time()
    output = diffusion_generate(
        model, 
        input_ids, 
        steps=128, 
        gen_length=128, 
        block_length=32, 
        temperature=0., 
        cfg_scale=0., 
        remasking='low_confidence'
    )
    generation_time = time.time() - start_time
    
    # Decode output
    generated_text = tokenizer.batch_decode(
        output[:, input_ids.shape[1]:], 
        skip_special_tokens=True
    )[0]
    
    print(f"Generated text: {generated_text}")
    print(f"Generation time: {generation_time:.2f} seconds")
    print(f"Generated tokens: {output.shape[1] - input_ids.shape[1]}")
    
    return generated_text, generation_time


def test_nano_vllm(model_path: str, prompt: str):
    """Test the nano-vLLM integration"""
    print("=" * 60)
    print("Testing nano-vLLM Integration")
    print("=" * 60)
    
    if not NANO_VLLM_AVAILABLE:
        print("nano-vLLM not available. Skipping this test.")
        return None, 0
    
    try:
        # Initialize nano-vLLM
        llm = LLM(
            model_path,
            enforce_eager=True,
            tensor_parallel_size=1,
            max_model_len=2048,
            gpu_memory_utilization=0.8,
            trust_remote_code=True  # Required for LLaDA model
        )
        
        # Sampling parameters
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=128,
            top_p=0.9
        )
        
        print(f"Prompt: {prompt}")
        
        # Generate with nano-vLLM
        start_time = time.time()
        outputs = llm.generate([prompt], sampling_params)
        generation_time = time.time() - start_time
        
        generated_text = outputs[0]['text']
        
        print(f"Generated text: {generated_text}")
        print(f"Generation time: {generation_time:.2f} seconds")
        
        return generated_text, generation_time
        
    except Exception as e:
        print(f"Error with nano-vLLM: {e}")
        return None, 0


def main():
    # Configuration
    model_path = "GSAI-ML/LLaDA-8B-Instruct"  # Can be local path or HF model ID
    prompt = "Lily can run 12 kilometers per hour for 4 hours. After that, she runs 6 kilometers per hour. How many kilometers can she run in 8 hours?"
    
    print("LLaDA Model Comparison Test")
    print("=" * 60)
    print(f"Model: {model_path}")
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print()
    
    # Test original diffusion method
    try:
        diffusion_text, diffusion_time = test_original_diffusion(model_path, prompt)
    except Exception as e:
        print(f"Error with original diffusion method: {e}")
        diffusion_text, diffusion_time = None, 0
    
    print()
    
    # Test nano-vLLM method
    try:
        nano_text, nano_time = test_nano_vllm(model_path, prompt)
    except Exception as e:
        print(f"Error with nano-vLLM method: {e}")
        nano_text, nano_time = None, 0
    
    # Summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    if diffusion_time > 0:
        print(f"Original Diffusion: {diffusion_time:.2f}s")
    else:
        print("Original Diffusion: Failed")
        
    if nano_time > 0:
        print(f"nano-vLLM: {nano_time:.2f}s")
        if diffusion_time > 0:
            speedup = diffusion_time / nano_time
            print(f"Speedup: {speedup:.2f}x")
    else:
        print("nano-vLLM: Failed")
    
    print()
    print("Note: The two methods may produce different outputs due to different generation approaches:")
    print("- Original: Diffusion-based generation (parallel token generation)")
    print("- nano-vLLM: Autoregressive generation (sequential token generation)")


if __name__ == "__main__":
    main()
