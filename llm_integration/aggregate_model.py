"""
Aggregate Model: Combined TinyLlama + Phi-3-Mini + Task Heads
Architecture:
- Bottom Layers (1-4): TinyLlama layers 0-3 (hidden_dim=2048)
- Top Layers (5-12): Phi-3-Mini layers 0-7 (hidden_dim=3072)
- Single Projection Layer: Linear(2048, 3072) + LayerNorm
- Task-specific output heads

Note: Units are trained separately on Kaggle and loaded as frozen models.
Only the LLM part is trained during integration.
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
import yaml
from peft import LoraConfig, get_peft_model, TaskType
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class AggregateModel(nn.Module):
    """Integrated model combining TinyLlama, Phi-3-Mini, and task heads."""
    
    def __init__(self, config_path='configs/config.yaml'):
        """
        Args:
            config_path: str, path to config file
        """
        super(AggregateModel, self).__init__()
        
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        llm_config = self.config['llm']
        task_config = self.config['task_heads']
        
        # Load TinyLlama layers 0-3
        print("Loading TinyLlama layers 0-3...")
        
        # Apply 4-bit quantization if enabled
        if llm_config.get('use_4bit_quantization', False):
            try:
                from transformers import BitsAndBytesConfig
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4"
                )
                print("Using 4-bit quantization for TinyLlama")
            except ImportError:
                print("Warning: bitsandbytes not available, using FP16 instead")
                quantization_config = None
        else:
            quantization_config = None
        
        self.tinyllama = AutoModel.from_pretrained(
            "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            torch_dtype=torch.float16,
            device_map="auto",
            quantization_config=quantization_config
        )
        
        # Extract layers 0-3
        self.tinyllama_layers = nn.ModuleList([
            self.tinyllama.model.layers[i] 
            for i in llm_config['tinyllama_layers']
        ])
        
        # Load Phi-3-Mini layers 0-7
        print("Loading Phi-3-Mini layers 0-7...")
        
        # Apply 4-bit quantization if enabled
        if llm_config.get('use_4bit_quantization', False) and quantization_config:
            print("Using 4-bit quantization for Phi-3-Mini")
        
        self.phi3 = AutoModel.from_pretrained(
            "microsoft/Phi-3-mini-4k-instruct",
            torch_dtype=torch.float16,
            device_map="auto",
            quantization_config=quantization_config
        )
        
        # Extract layers 0-7
        self.phi3_layers = nn.ModuleList([
            self.phi3.layers[i]
            for i in llm_config['phi3_layers']
        ])
        
        # Projection layer: TinyLlama (2048) -> Phi-3 (3072)
        self.projection = nn.Sequential(
            nn.Linear(llm_config['tinyllama_hidden_dim'], 
                     llm_config['phi3_hidden_dim']),
            nn.LayerNorm(llm_config['phi3_hidden_dim'])
        )
        
        # Unit embedding projection: 128 -> 2048
        self.unit_embedding_proj = nn.Linear(
            llm_config['unit_embedding_dim'],
            llm_config['task_token_dim']
        )
        
        # Task tokens (3 tasks: traffic_flow, congestion, anomaly)
        self.task_tokens = nn.Embedding(3, llm_config['task_token_dim'])
        
        # Task-specific output heads
        self.traffic_flow_head = nn.Linear(
            llm_config['phi3_hidden_dim'],
            task_config['traffic_flow']['output_timesteps'] * 
            task_config['traffic_flow']['num_nodes']
        )
        
        self.congestion_head = nn.Linear(
            llm_config['phi3_hidden_dim'],
            task_config['congestion']['grid_size'] * 
            task_config['congestion']['grid_size'] * 
            task_config['congestion']['num_classes']
        )
        
        self.anomaly_head = nn.Linear(
            llm_config['phi3_hidden_dim'],
            task_config['anomaly']['num_classes']
        )
        
        # Embedding dimension for TinyLlama
        self.tinyllama_embed_dim = llm_config['tinyllama_hidden_dim']
        self.phi3_embed_dim = llm_config['phi3_hidden_dim']
        
    def forward(self, unit_embedding, task_id, attention_mask=None):
        """
        Forward pass through integrated model.
        
        Args:
            unit_embedding: torch.Tensor, shape (batch, 128) - unit output embedding
            task_id: torch.Tensor, shape (batch,) - task ID (0=traffic, 1=congestion, 2=anomaly)
            attention_mask: torch.Tensor, optional attention mask
        
        Returns:
            output: torch.Tensor, task-specific output
            hidden_state: torch.Tensor, final hidden state for embedding extraction
        """
        batch_size = unit_embedding.size(0)
        
        # Project unit embedding to TinyLlama dimension
        unit_emb_proj = self.unit_embedding_proj(unit_embedding)  # (batch, 2048)
        
        # Get task token
        task_token = self.task_tokens(task_id)  # (batch, 2048)
        
        # Create input sequence: [TASK_TOKEN] [UNIT_EMB] [PAD] [PAD]
        # Reshape for transformer: (batch, seq_len, hidden_dim)
        pad_token = torch.zeros(batch_size, 2, self.tinyllama_embed_dim, 
                               device=unit_embedding.device, dtype=unit_emb_proj.dtype)
        
        # Stack: [TASK_TOKEN, UNIT_EMB, PAD, PAD]
        input_sequence = torch.stack([
            task_token,      # (batch, 2048)
            unit_emb_proj,   # (batch, 2048)
            pad_token[:, 0], # (batch, 2048)
            pad_token[:, 1]  # (batch, 2048)
        ], dim=1)  # (batch, 4, 2048)
        
        # Pass through TinyLlama layers
        hidden_states = input_sequence
        for layer in self.tinyllama_layers:
            hidden_states = layer(hidden_states)[0]  # (batch, 4, 2048)
        
        # Project to Phi-3 dimension
        hidden_states = self.projection(hidden_states)  # (batch, 4, 3072)
        
        # Pass through Phi-3 layers
        for layer in self.phi3_layers:
            hidden_states = layer(hidden_states)[0]  # (batch, 4, 3072)
        
        # Use last token (UNIT_EMB position) for task head
        final_hidden = hidden_states[:, 1, :]  # (batch, 3072)
        
        # Route to appropriate task head
        outputs = []
        for i in range(batch_size):
            task = task_id[i].item()
            if task == 0:  # Traffic flow
                output = self.traffic_flow_head(final_hidden[i:i+1])
                outputs.append(output)
            elif task == 1:  # Congestion
                output = self.congestion_head(final_hidden[i:i+1])
                outputs.append(output)
            else:  # Anomaly
                output = self.anomaly_head(final_hidden[i:i+1])
                outputs.append(output)
        
        output = torch.cat(outputs, dim=0)
        
        return output, final_hidden
    
    def apply_lora(self, rank=16):
        """
        Apply LoRA to Phi-3 layers only.
        
        Args:
            rank: int, LoRA rank
        """
        # Configure LoRA
        lora_config = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=rank,
            lora_alpha=rank * 2,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
            lora_dropout=0.1,
        )
        
        # Apply LoRA to Phi-3 layers
        for i, layer in enumerate(self.phi3_layers):
            self.phi3_layers[i] = get_peft_model(layer, lora_config)
        
        print(f"Applied LoRA (rank={rank}) to Phi-3 layers")


def load_aggregate_model(checkpoint_path=None, config_path='configs/config.yaml', 
                        use_lora=True, lora_rank=16):
    """
    Load aggregate model, optionally from checkpoint.
    
    Args:
        checkpoint_path: str, optional path to checkpoint
        config_path: str, path to config file
        use_lora: bool, whether to apply LoRA
        lora_rank: int, LoRA rank
    
    Returns:
        AggregateModel: loaded model
    """
    model = AggregateModel(config_path)
    
    if use_lora:
        model.apply_lora(lora_rank)
    
    if checkpoint_path:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        if 'llm' in checkpoint:
            model.load_state_dict(checkpoint['llm'], strict=False)
        else:
            model.load_state_dict(checkpoint, strict=False)
        print(f"Loaded checkpoint from {checkpoint_path}")
    
    return model


if __name__ == "__main__":
    # Test forward pass
    model = AggregateModel()
    
    # Dummy inputs
    batch_size = 2
    unit_emb = torch.randn(batch_size, 128)
    task_ids = torch.tensor([0, 1])  # Traffic flow and congestion
    
    output, hidden = model(unit_emb, task_ids)
    print(f"Output shape: {output.shape}")
    print(f"Hidden state shape: {hidden.shape}")

