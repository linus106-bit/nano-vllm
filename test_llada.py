#!/usr/bin/env python3
"""
Test script for LLaDA model integration with nano-vLLM
"""

import torch
from nanovllm import LLM, SamplingParams


def main():
    # Test with LLaDA model
    print("Testing LLaDA model with nano-vLLM...")
    
    # You'll need to download the model first:
    # huggingface-cli download GSAI-ML/LLaDA-8B-Instruct --local-dir ./LLaDA-8B-Instruct
    model_path = "./LLaDA-8B-Instruct"  # Update this path as needed
    
    try:
        # Initialize the LLM with LLaDA model
        llm = LLM(
            model_path,
            enforce_eager=True,  # Start with eager mode for debugging
            tensor_parallel_size=1,
            max_model_len=2048,  # Adjust based on your GPU memory
            gpu_memory_utilization=0.8,
            trust_remote_code=True  # Required for LLaDA model
        )
        
        # Test prompt
        prompt = "Lily can run 12 kilometers per hour for 4 hours. After that, she runs 6 kilometers per hour. How many kilometers can she run in 8 hours?"
        
        # Sampling parameters
        sampling_params = SamplingParams(
            temperature=0.0,  # Deterministic for testing
            max_tokens=128,
            top_p=0.9
        )
        
        print(f"Prompt: {prompt}")
        print("Generating response...")
        
        # Generate response
        outputs = llm.generate([prompt], sampling_params)
        
        # Print results
        for output in outputs:
            print(f"Generated text: {output['text']}")
            
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure you have downloaded the LLaDA model to the specified path.")
        print("Use: huggingface-cli download GSAI-ML/LLaDA-8B-Instruct --local-dir ./LLaDA-8B-Instruct")


if __name__ == "__main__":
    main()
