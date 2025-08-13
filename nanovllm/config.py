import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    trust_remote_code: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        
        # Load config first without trust_remote_code to check model type
        temp_config = AutoConfig.from_pretrained(self.model, trust_remote_code=False)
        
        # Auto-detect if trust_remote_code is needed
        from nanovllm.models import should_use_trust_remote_code
        if not self.trust_remote_code and should_use_trust_remote_code(temp_config):
            self.trust_remote_code = True
        
        # Load config with proper trust_remote_code setting
        self.hf_config = AutoConfig.from_pretrained(self.model, trust_remote_code=self.trust_remote_code)
        
        # Handle LLaDA-specific attribute names from configuration_llada.py
        max_position_embeddings = getattr(
            self.hf_config, 
            'n_positions', 
            getattr(self.hf_config, 'max_position_embeddings', 32768)
        )
        self.max_model_len = min(self.max_model_len, max_position_embeddings)
        assert self.max_num_batched_tokens >= self.max_model_len
