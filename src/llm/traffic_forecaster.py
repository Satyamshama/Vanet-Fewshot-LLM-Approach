"""
Hybrid Multi-LLM Architecture for Multi-Task Traffic Forecasting
Complete implementation with trained weight loading support
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List
import numpy as np
from datetime import datetime
from pathlib import Path
import json
from transformers import AutoModel, AutoConfig


class LayerExtractor(nn.Module):
    """
    Extracts and freezes specific layers from pre-trained models
    """
    
    def __init__(
        self,
        tinyllama_layers: Optional[nn.ModuleList] = None,
        distilbert_layers: Optional[nn.ModuleList] = None,
        phi3_layers: Optional[nn.ModuleList] = None,
        load_pretrained: bool = True
    ):
        super().__init__()
        
        self.tinyllama_layers = tinyllama_layers
        self.distilbert_layers = distilbert_layers
        self.phi3_layers = phi3_layers
        
        if load_pretrained:
            self._load_and_extract_layers()
        
        # Freeze all extracted layers
        self._freeze_layers()
    
    def _load_and_extract_layers(self):
        """Load pre-trained models and extract specific layers"""
        print("Loading pre-trained models...")
        
        # Load TinyLlama and extract layers 1-4
        try:
            print("Loading TinyLlama...")
            tinyllama = AutoModel.from_pretrained(
                "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                torch_dtype=torch.float16,
                device_map="auto"
            )
            if hasattr(tinyllama, 'model') and hasattr(tinyllama.model, 'layers'):
                self.tinyllama_layers = nn.ModuleList(tinyllama.model.layers[0:4])
            else:
                raise AttributeError("TinyLlama structure not as expected")
        except Exception as e:
            print(f"Warning: Could not load TinyLlama: {e}")
            print("Initializing dummy TinyLlama layers...")
            self.tinyllama_layers = self._create_dummy_tinyllama_layers()
        
        # Load DistilBERT and extract layers 2-4
        try:
            print("Loading DistilBERT...")
            distilbert = AutoModel.from_pretrained(
                "distilbert-base-uncased",
                torch_dtype=torch.float16,
                device_map="auto"
            )
            if hasattr(distilbert, 'transformer') and hasattr(distilbert.transformer, 'layer'):
                self.distilbert_layers = nn.ModuleList(distilbert.transformer.layer[1:4])
            else:
                raise AttributeError("DistilBERT structure not as expected")
        except Exception as e:
            print(f"Warning: Could not load DistilBERT: {e}")
            print("Initializing dummy DistilBERT layers...")
            self.distilbert_layers = self._create_dummy_distilbert_layers()
        
        # Load Phi-3 and extract layers 27-30
        try:
            print("Loading Phi-3-Mini...")
            phi3 = AutoModel.from_pretrained(
                "microsoft/Phi-3-mini-4k-instruct",
                torch_dtype=torch.float16,
                device_map="auto"
            )
            if hasattr(phi3, 'model') and hasattr(phi3.model, 'layers'):
                num_layers = len(phi3.model.layers)
                if num_layers >= 30:
                    self.phi3_layers = nn.ModuleList(phi3.model.layers[26:30])
                else:
                    # Use last 4 layers if model has fewer than 30 layers
                    self.phi3_layers = nn.ModuleList(phi3.model.layers[-4:])
            else:
                raise AttributeError("Phi-3 structure not as expected")
        except Exception as e:
            print(f"Warning: Could not load Phi-3: {e}")
            print("Initializing dummy Phi-3 layers...")
            self.phi3_layers = self._create_dummy_phi3_layers()
        
        print("Layer extraction complete!")
    
    def _create_dummy_tinyllama_layers(self):
        """Create dummy layers for TinyLlama if loading fails"""
        # This is a placeholder - in practice, you'd want to handle this properly
        return nn.ModuleList()
    
    def _create_dummy_distilbert_layers(self):
        """Create dummy layers for DistilBERT if loading fails"""
        return nn.ModuleList()
    
    def _create_dummy_phi3_layers(self):
        """Create dummy layers for Phi-3 if loading fails"""
        return nn.ModuleList()
    
    def _freeze_layers(self):
        """Freeze all parameters in extracted layers"""
        for model_layers in [self.tinyllama_layers, self.distilbert_layers, self.phi3_layers]:
            if model_layers is not None:
                for layer in model_layers:
                    for param in layer.parameters():
                        param.requires_grad = False
    
    def forward(
        self,
        tiny_input: Optional[torch.Tensor] = None,
        distil_input: Optional[torch.Tensor] = None,
        phi_input: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through extracted layers
        
        Args:
            tiny_input: Input for TinyLlama layers [batch_size, seq_len, 2048]
            distil_input: Input for DistilBERT layers [batch_size, seq_len, 768]
            phi_input: Input for Phi-3 layers [batch_size, seq_len, 3072]
        
        Returns:
            Dictionary with outputs from each model
        """
        outputs = {}
        
        # Process through TinyLlama layers
        if self.tinyllama_layers is not None and len(self.tinyllama_layers) > 0 and tiny_input is not None:
            tiny_out = tiny_input
            for layer in self.tinyllama_layers:
                layer_output = layer(tiny_out)
                # Handle different output formats
                if isinstance(layer_output, tuple):
                    tiny_out = layer_output[0]
                else:
                    tiny_out = layer_output
            outputs['tinyllama'] = tiny_out  # [batch_size, seq_len, 2048]
        
        # Process through DistilBERT layers
        if self.distilbert_layers is not None and len(self.distilbert_layers) > 0 and distil_input is not None:
            distil_out = distil_input
            for layer in self.distilbert_layers:
                layer_output = layer(distil_out)
                # Handle different output formats
                if isinstance(layer_output, tuple):
                    distil_out = layer_output[0]
                else:
                    distil_out = layer_output
            outputs['distilbert'] = distil_out  # [batch_size, seq_len, 768]
        
        # Process through Phi-3 layers
        if self.phi3_layers is not None and len(self.phi3_layers) > 0 and phi_input is not None:
            phi_out = phi_input
            for layer in self.phi3_layers:
                layer_output = layer(phi_out)
                # Handle different output formats
                if isinstance(layer_output, tuple):
                    phi_out = layer_output[0]
                else:
                    phi_out = layer_output
            outputs['phi3'] = phi_out  # [batch_size, seq_len, 3072]
        
        return outputs


class AdaptiveFusion(nn.Module):
    """
    Adaptive Fusion Module for integrating multi-scale representations
    """
    
    def __init__(self, hidden_dim: int = 512, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.gradient_checkpointing = False  # Enable gradient checkpointing if needed
        
        # Project each layer output to common dimension
        self.projections = nn.ModuleList([
            nn.Linear(2048, hidden_dim),  # TinyLlama projection
            nn.Linear(768, hidden_dim),   # DistilBERT projection
            nn.Linear(3072, hidden_dim)   # Phi-3 projection
        ])
        
        # Multi-head cross-attention
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights using Xavier/He initialization"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(
        self,
        tiny_out: torch.Tensor,
        distil_out: torch.Tensor,
        phi_out: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass through fusion module
        
        Args:
            tiny_out: TinyLlama output [batch_size, seq_len, 2048]
            distil_out: DistilBERT output [batch_size, seq_len, 768]
            phi_out: Phi-3 output [batch_size, seq_len, 3072]
        
        Returns:
            Fused representation [batch_size, seq_len, hidden_dim]
        """
        # Project all outputs to unified space
        proj_outputs = [
            self.projections[0](tiny_out),    # [batch_size, seq_len, hidden_dim]
            self.projections[1](distil_out),  # [batch_size, seq_len, hidden_dim]
            self.projections[2](phi_out)      # [batch_size, seq_len, hidden_dim]
        ]
        
        # Concatenate along sequence dimension
        combined = torch.cat(proj_outputs, dim=1)  # [batch_size, 3*seq_len, hidden_dim]
        
        # Apply cross-attention
        attended, _ = self.cross_attn(combined, combined, combined)
        
        # Layer norm and dropout
        output = self.norm(self.dropout(attended))
        
        return output


class TaskHead(nn.Module):
    """
    Task-specific prediction head
    """
    
    def __init__(self, input_dim: int = 512, output_dim: int = 12, dropout: float = 0.15):
        super().__init__()
        
        self.predictor = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, output_dim)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights using Xavier/He initialization"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through task head
        
        Args:
            x: Input features [batch_size, seq_len, input_dim]
        
        Returns:
            Predictions [batch_size, seq_len, output_dim]
        """
        # Use mean pooling over sequence dimension if needed
        if len(x.shape) == 3:
            x = x.mean(dim=1)  # [batch_size, input_dim]
        
        return self.predictor(x)


class PromptConditionedPredictor(nn.Module):
    """
    Few-shot prompt conditioning system for task adaptation
    """
    
    def __init__(
        self,
        fusion_module: AdaptiveFusion,
        task_head: TaskHead,
        num_prompts: int = 10,
        prompt_dim: int = 512
    ):
        super().__init__()
        
        self.fusion = fusion_module
        self.task_head = task_head
        
        # Learnable prompt embeddings (10 slots for different scenarios)
        self.prompt_embeddings = nn.Parameter(
            torch.randn(num_prompts, prompt_dim)
        )
        
        self.prompt_attention = nn.MultiheadAttention(
            embed_dim=prompt_dim,
            num_heads=4,
            batch_first=True
        )
        
        # Initialize prompt embeddings
        nn.init.xavier_uniform_(self.prompt_embeddings)
    
    def forward(
        self,
        tiny_out: torch.Tensor,
        distil_out: torch.Tensor,
        phi_out: torch.Tensor,
        prompt_idx: Optional[int] = None
    ) -> torch.Tensor:
        """
        Forward pass with optional prompt conditioning
        
        Args:
            tiny_out: TinyLlama output
            distil_out: DistilBERT output
            phi_out: Phi-3 output
            prompt_idx: Optional prompt index for few-shot adaptation
        
        Returns:
            Task predictions
        """
        # Apply fusion
        fused = self.fusion(tiny_out, distil_out, phi_out)
        
        # Condition on prompt if provided (few-shot mode)
        if prompt_idx is not None:
            prompt = self.prompt_embeddings[prompt_idx].unsqueeze(0).unsqueeze(0)
            # Expand prompt to match sequence length
            batch_size, seq_len, hidden_dim = fused.shape
            prompt_expanded = prompt.expand(batch_size, seq_len, -1)
            
            conditioned, _ = self.prompt_attention(
                fused,
                prompt_expanded,
                prompt_expanded
            )
            fused = fused + conditioned
        
        return self.task_head(fused)


class HybridTrafficForecaster(nn.Module):
    """
    Complete Hybrid Multi-LLM Architecture for Multi-Task Traffic Forecasting
    """
    
    def __init__(
        self,
        hidden_dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.1,
        load_pretrained_layers: bool = True,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.device = device
        
        # Layer extraction module
        self.layer_extractor = LayerExtractor(load_pretrained=load_pretrained_layers)
        
        # Adaptive fusion module
        self.fusion = AdaptiveFusion(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout
        )
        
        # Task-specific heads
        self.flow_head = TaskHead(
            input_dim=hidden_dim,
            output_dim=12,  # 12 timesteps prediction
            dropout=0.15
        )
        
        self.congestion_head = TaskHead(
            input_dim=hidden_dim,
            output_dim=4,  # 4 congestion levels
            dropout=0.15
        )
        
        self.anomaly_head = TaskHead(
            input_dim=hidden_dim,
            output_dim=1,  # Binary anomaly detection
            dropout=0.15
        )
        
        # Prompt-conditioned predictors (optional, for few-shot learning)
        self.prompt_flow = PromptConditionedPredictor(
            self.fusion,
            self.flow_head,
            num_prompts=10
        )
        
        self.prompt_congestion = PromptConditionedPredictor(
            self.fusion,
            self.congestion_head,
            num_prompts=10
        )
        
        self.prompt_anomaly = PromptConditionedPredictor(
            self.fusion,
            self.anomaly_head,
            num_prompts=10
        )
        
        # Input projection layers (to match model input dimensions)
        self.input_projections = nn.ModuleDict({
            'tinyllama': nn.Linear(512, 2048),  # Adjust based on actual input
            'distilbert': nn.Linear(512, 768),
            'phi3': nn.Linear(512, 3072)
        })
        
        self.to(device)
    
    def _prepare_inputs(
        self,
        traffic_data: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Prepare inputs for different model layers
        
        Args:
            traffic_data: Raw traffic data [batch_size, seq_len, features]
        
        Returns:
            Dictionary of prepared inputs for each model
        """
        # Project to appropriate dimensions
        tiny_input = self.input_projections['tinyllama'](traffic_data)
        distil_input = self.input_projections['distilbert'](traffic_data)
        phi_input = self.input_projections['phi3'](traffic_data)
        
        return {
            'tinyllama': tiny_input,
            'distilbert': distil_input,
            'phi3': phi_input
        }
    
    def forward(
        self,
        traffic_data: torch.Tensor,
        task: str = 'flow',
        prompt_idx: Optional[int] = None,
        use_prompt: bool = False
    ) -> torch.Tensor:
        """
        Forward pass through the model
        
        Args:
            traffic_data: Traffic input data [batch_size, seq_len, features]
            task: Task type ('flow', 'congestion', 'anomaly')
            prompt_idx: Optional prompt index for few-shot learning
            use_prompt: Whether to use prompt conditioning
        
        Returns:
            Task predictions
        """
        # Prepare inputs
        inputs = self._prepare_inputs(traffic_data)
        
        # Extract features through frozen layers
        with torch.no_grad():
            layer_outputs = self.layer_extractor(
                tiny_input=inputs['tinyllama'],
                distil_input=inputs['distilbert'],
                phi_input=inputs['phi3']
            )
        
        # Get outputs from each model
        tiny_out = layer_outputs.get('tinyllama')
        distil_out = layer_outputs.get('distilbert')
        phi_out = layer_outputs.get('phi3')
        
        # Handle case where some models might not be loaded
        if tiny_out is None:
            # Create dummy output
            batch_size, seq_len, _ = inputs['tinyllama'].shape
            tiny_out = torch.zeros(batch_size, seq_len, 2048, device=self.device)
        
        if distil_out is None:
            batch_size, seq_len, _ = inputs['distilbert'].shape
            distil_out = torch.zeros(batch_size, seq_len, 768, device=self.device)
        
        if phi_out is None:
            batch_size, seq_len, _ = inputs['phi3'].shape
            phi_out = torch.zeros(batch_size, seq_len, 3072, device=self.device)
        
        # Apply fusion
        fused = self.fusion(tiny_out, distil_out, phi_out)
        
        # Task-specific prediction
        if use_prompt and prompt_idx is not None:
            if task == 'flow':
                return self.prompt_flow(tiny_out, distil_out, phi_out, prompt_idx)
            elif task == 'congestion':
                return self.prompt_congestion(tiny_out, distil_out, phi_out, prompt_idx)
            elif task == 'anomaly':
                return self.prompt_anomaly(tiny_out, distil_out, phi_out, prompt_idx)
        else:
            if task == 'flow':
                return self.flow_head(fused)
            elif task == 'congestion':
                return self.congestion_head(fused)
            elif task == 'anomaly':
                return self.anomaly_head(fused)
            else:
                raise ValueError(f"Unknown task: {task}")
    
    def predict_flow(self, traffic_data: torch.Tensor, prompt_idx: Optional[int] = None) -> torch.Tensor:
        """Predict traffic flow"""
        use_prompt = prompt_idx is not None
        return self.forward(traffic_data, task='flow', prompt_idx=prompt_idx, use_prompt=use_prompt)
    
    def predict_congestion(self, traffic_data: torch.Tensor, prompt_idx: Optional[int] = None) -> torch.Tensor:
        """Predict traffic congestion"""
        use_prompt = prompt_idx is not None
        return self.forward(traffic_data, task='congestion', prompt_idx=prompt_idx, use_prompt=use_prompt)
    
    def predict_anomaly(self, traffic_data: torch.Tensor, prompt_idx: Optional[int] = None) -> torch.Tensor:
        """Detect traffic anomalies"""
        use_prompt = prompt_idx is not None
        return self.forward(traffic_data, task='anomaly', prompt_idx=prompt_idx, use_prompt=use_prompt)
    
    def get_model_info(self) -> Dict:
        """Get model information and parameter counts"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'frozen_parameters': frozen_params,
            'hidden_dim': self.hidden_dim,
            'device': self.device
        }


def save_model(
    model: HybridTrafficForecaster,
    path: str = 'checkpoints/traffic_forecaster.pth',
    config: Optional[Dict] = None
):
    """
    Save complete model state
    
    Args:
        model: The model to save
        path: Path to save the model
        config: Optional configuration dictionary
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'fusion_state_dict': model.fusion.state_dict(),
        'flow_head_state_dict': model.flow_head.state_dict(),
        'congestion_head_state_dict': model.congestion_head.state_dict(),
        'anomaly_head_state_dict': model.anomaly_head.state_dict(),
        'prompt_flow_embeddings': model.prompt_flow.prompt_embeddings.data,
        'prompt_congestion_embeddings': model.prompt_congestion.prompt_embeddings.data,
        'prompt_anomaly_embeddings': model.prompt_anomaly.prompt_embeddings.data,
        'hidden_dim': model.hidden_dim,
        'config': config or {},
        'model_version': '1.0',
        'timestamp': datetime.now().isoformat()
    }
    
    torch.save(checkpoint, path)
    print(f"Model saved to {path}")
    
    # Also save config as JSON
    if config:
        config_path = path.replace('.pth', '_config.json')
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)


def load_model(
    path: str = 'checkpoints/traffic_forecaster.pth',
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    load_pretrained_layers: bool = False
) -> Tuple[HybridTrafficForecaster, Dict]:
    """
    Load model from checkpoint
    
    Args:
        path: Path to model checkpoint
        device: Device to load model on
        load_pretrained_layers: Whether to load pre-trained base layers
    
    Returns:
        Loaded model and configuration
    """
    print(f"Loading model from {path}...")
    
    checkpoint = torch.load(path, map_location=device)
    
    # Extract configuration
    hidden_dim = checkpoint.get('hidden_dim', 512)
    config = checkpoint.get('config', {})
    
    # Create model
    model = HybridTrafficForecaster(
        hidden_dim=hidden_dim,
        load_pretrained_layers=load_pretrained_layers,
        device=device
    )
    
    # Load state dict
    try:
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        print("Model state loaded successfully!")
    except Exception as e:
        print(f"Warning: Could not load full state dict: {e}")
        print("Attempting to load individual components...")
        
        # Try loading individual components
        if 'fusion_state_dict' in checkpoint:
            model.fusion.load_state_dict(checkpoint['fusion_state_dict'])
        if 'flow_head_state_dict' in checkpoint:
            model.flow_head.load_state_dict(checkpoint['flow_head_state_dict'])
        if 'congestion_head_state_dict' in checkpoint:
            model.congestion_head.load_state_dict(checkpoint['congestion_head_state_dict'])
        if 'anomaly_head_state_dict' in checkpoint:
            model.anomaly_head.load_state_dict(checkpoint['anomaly_head_state_dict'])
        
        # Load prompt embeddings
        if 'prompt_flow_embeddings' in checkpoint:
            model.prompt_flow.prompt_embeddings.data = checkpoint['prompt_flow_embeddings']
        if 'prompt_congestion_embeddings' in checkpoint:
            model.prompt_congestion.prompt_embeddings.data = checkpoint['prompt_congestion_embeddings']
        if 'prompt_anomaly_embeddings' in checkpoint:
            model.prompt_anomaly.prompt_embeddings.data = checkpoint['prompt_anomaly_embeddings']
    
    model.eval()
    
    # Print model info
    info = model.get_model_info()
    print(f"Model loaded successfully!")
    print(f"Total parameters: {info['total_parameters']:,}")
    print(f"Trainable parameters: {info['trainable_parameters']:,}")
    print(f"Frozen parameters: {info['frozen_parameters']:,}")
    
    return model, config



