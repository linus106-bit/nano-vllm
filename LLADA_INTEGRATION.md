# LLaDA Model Integration with nano-vLLM

This document explains how to use the [LLaDA-8B-Instruct](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct) model with the nano-vLLM framework.

## Overview

LLaDA (Large Language and Diffusion Assistant) is an 8B parameter model that rivals LLaMA3 8B in performance. This integration allows you to use LLaDA with nano-vLLM's optimized inference engine instead of the original diffusion-based generation method.

## Key Differences

### Original LLaDA Generation
- **Method**: Diffusion-based generation with parallel token generation
- **Approach**: Uses masking and iterative refinement with full attention
- **Speed**: Slower due to multiple diffusion steps
- **Memory**: Higher memory usage during generation

### nano-vLLM Integration
- **Method**: Traditional autoregressive generation with full attention
- **Approach**: Sequential token generation with KV-cache optimization
- **Attention**: Full attention (non-causal) allowing all tokens to attend to each other
- **Speed**: Faster with optimizations like prefix caching, CUDA graphs
- **Memory**: More efficient memory usage

## Installation and Setup

1. **Install nano-vLLM** (if not already installed):
   ```bash
   pip install git+https://github.com/GeeeekExplorer/nano-vllm.git
   ```

2. **Download the LLaDA model**:
   ```bash
   huggingface-cli download GSAI-ML/LLaDA-8B-Instruct \
     --local-dir ./LLaDA-8B-Instruct \
     --local-dir-use-symlinks False
   ```

## Important: trust_remote_code Requirement

LLaDA models require `trust_remote_code=True` because they use custom model code. The nano-vLLM integration automatically detects LLaDA models and sets this parameter, but you can also set it explicitly:

```python
llm = LLM(
    "GSAI-ML/LLaDA-8B-Instruct",
    trust_remote_code=True,  # Required for LLaDA
    # ... other parameters
)
```

**Note**: The integration automatically detects LLaDA models and sets `trust_remote_code=True` by default, so you don't need to specify it manually unless you want to override the default behavior.

## Usage Examples

### Basic Usage with nano-vLLM

```python
from nanovllm import LLM, SamplingParams

# Initialize the model
llm = LLM(
    "./LLaDA-8B-Instruct",  # or "GSAI-ML/LLaDA-8B-Instruct"
    enforce_eager=True,
    tensor_parallel_size=1,
    max_model_len=2048,
    gpu_memory_utilization=0.8,
    trust_remote_code=True  # Required for LLaDA model
)

# Create sampling parameters
sampling_params = SamplingParams(
    temperature=0.6,
    max_tokens=256,
    top_p=0.9
)

# Generate text
prompt = "Explain the concept of machine learning in simple terms."
outputs = llm.generate([prompt], sampling_params)
print(outputs[0]['text'])
```

### Comparison with Original Method

```python
# Original diffusion-based generation
from llada import generate as diffusion_generate
from transformers import AutoTokenizer, AutoModel

model = AutoModel.from_pretrained(
    "GSAI-ML/LLaDA-8B-Instruct", 
    trust_remote_code=True,
    torch_dtype=torch.bfloat16
).cuda().eval()

tokenizer = AutoTokenizer.from_pretrained(
    "GSAI-ML/LLaDA-8B-Instruct", 
    trust_remote_code=True
)

# Format prompt and generate
messages = [{"role": "user", "content": prompt}]
formatted_prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
input_ids = tokenizer(formatted_prompt)['input_ids']
input_ids = torch.tensor(input_ids).cuda().unsqueeze(0)

output = diffusion_generate(
    model, input_ids, 
    steps=128, gen_length=128, block_length=32,
    temperature=0., cfg_scale=0., remasking='low_confidence'
)

result = tokenizer.batch_decode(output[:, input_ids.shape[1]:], skip_special_tokens=True)[0]
```

## Testing Scripts

### Quick Test
```bash
python test_llada.py
```

### Full Attention Test
```bash
python test_full_attention.py
```

### trust_remote_code Test
```bash
python test_trust_remote_code.py
```

### Configuration Test
```bash
python test_llada_config.py
```

### Final Configuration Test
```bash
python test_llada_final.py
```

### Comprehensive Comparison
```bash
python llada_comparison.py
```

This will run both the original diffusion method and the nano-vLLM integration, showing performance comparisons.

## Configuration Options

### nano-vLLM Parameters
- `enforce_eager`: Set to `True` for debugging, `False` for CUDA graphs
- `tensor_parallel_size`: Number of GPUs for tensor parallelism
- `max_model_len`: Maximum sequence length
- `gpu_memory_utilization`: Fraction of GPU memory to use
- `max_num_batched_tokens`: Maximum tokens per batch
- `max_num_seqs`: Maximum number of sequences per batch
- `trust_remote_code`: Set to `True` for LLaDA and other custom models (auto-detected)

### Sampling Parameters
- `temperature`: Controls randomness (0.0 = deterministic)
- `max_tokens`: Maximum tokens to generate
- `top_p`: Nucleus sampling parameter
- `top_k`: Top-k sampling parameter
- `repetition_penalty`: Penalty for repeated tokens

## Full Attention Implementation

LLaDA uses **full attention** (non-causal) instead of causal attention, which is essential for diffusion-based generation:

### Why Full Attention?
- **Diffusion Process**: LLaDA's diffusion generation requires seeing the full context to predict masked tokens
- **Bidirectional Context**: Each token can attend to all other tokens in the sequence
- **Parallel Generation**: Enables the model to generate multiple tokens simultaneously during diffusion steps

### Implementation Details
- **LLaDAFullAttention**: Custom attention layer with `causal=False`
- **Flash Attention**: Uses flash-attn with full attention support
- **KV Cache**: Maintains compatibility with nano-vLLM's caching system
- **RoPE Embeddings**: Preserves positional encoding for full attention

### Performance Impact
- **Memory**: Full attention uses more memory than causal attention
- **Computation**: Slightly more expensive due to larger attention matrices
- **Compatibility**: Works with all nano-vLLM optimizations

## Performance Considerations

1. **Memory Usage**: LLaDA-8B requires significant GPU memory. Adjust `gpu_memory_utilization` and `max_model_len` based on your hardware.

2. **Full Attention Overhead**: Full attention uses more memory than causal attention. Consider reducing sequence length if needed.

3. **Batch Size**: For optimal throughput, experiment with `max_num_seqs` and `max_num_batched_tokens`.

4. **Sequence Length**: Longer sequences require more memory. Monitor GPU memory usage.

5. **CUDA Graphs**: Set `enforce_eager=False` for better performance after ensuring the model works correctly.

## Troubleshooting

### Common Issues

1. **Out of Memory**: Reduce `max_model_len`, `gpu_memory_utilization`, or `max_num_seqs`
2. **Model Loading Errors**: Ensure the model path is correct and the model is downloaded
3. **Import Errors**: Verify nano-vLLM is properly installed

### Debug Mode
```python
llm = LLM(
    model_path,
    enforce_eager=True,  # Disable CUDA graphs for debugging
    tensor_parallel_size=1,  # Single GPU
    max_model_len=1024,  # Smaller context window
    trust_remote_code=True,  # Required for LLaDA
)
```

## Model Architecture Details

The LLaDA model integration includes:

- **LLaDAAttention**: Multi-head attention with RoPE embeddings and full attention
- **LLaDAFullAttention**: Non-causal attention implementation for diffusion-based generation
- **LLaDAMLP**: Feed-forward network with SiLU activation
- **LLaDADecoderLayer**: Transformer decoder layer
- **LLaDAModel**: Complete model with embedding and normalization
- **LLaDAForCausalLM**: Language model wrapper with full attention support

### Configuration Differences

LLaDA uses specific configuration attribute names from `configuration_llada.py`:

| LLaDA Attribute | Standard HuggingFace | Description |
|----------------|---------------------|-------------|
| `d_model` | `hidden_size` | Hidden dimension size |
| `n_heads` | `num_attention_heads` | Number of attention heads |
| `n_kv_heads` | `num_key_value_heads` | Number of key-value heads |
| `n_layers` | `num_hidden_layers` | Number of transformer layers |
| `n_positions` | `max_position_embeddings` | Maximum sequence length |
| `d_ff` | `intermediate_size` | Feed-forward intermediate size |
| `vocab_size` | `vocab_size` | Vocabulary size |
| `rms_norm_eps` | `rms_norm_eps` | RMS normalization epsilon |

The integration directly uses these LLaDA-specific attribute names for proper model configuration.

The implementation follows nano-vLLM's patterns for:
- Tensor parallelism support
- Efficient weight loading
- KV-cache optimization
- CUDA graph compatibility

## License

This integration respects the original LLaDA model license (MIT) and nano-vLLM's licensing terms.
