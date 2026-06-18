import torch
import torch.nn as nn
import math
from typing import Optional

class PositionalEncoding(nn.Module):
    """Learnable positional encoding for transformer sequences."""
    
    def __init__(self, embed_dim: int, max_seq_len: int):
        """
        Args:
            embed_dim: Dimension of the embedding
            max_seq_len: Maximum sequence length
        """
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_seq_len, embed_dim))
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize positional embeddings using sine-cosine pattern."""
        position = torch.arange(self.pos_embedding.size(1)).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.pos_embedding.size(2), 2) * 
                           (-math.log(10000.0) / self.pos_embedding.size(2)))
        self.pos_embedding.data[0, :, 0::2] = torch.sin(position * div_term)
        self.pos_embedding.data[0, :, 1::2] = torch.cos(
            position * div_term[:self.pos_embedding.data[0, :, 1::2].size(-1)]
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch_size, seq_len, embed_dim)
        Returns:
            Tensor with positional encoding added
        """
        seq_len = x.size(1)
        if seq_len > self.pos_embedding.size(1):
            raise ValueError(
                f"sequence length {seq_len} exceeds max_seq_len "
                f"{self.pos_embedding.size(1)}"
            )
        return x + self.pos_embedding[:, :seq_len, :]

class StateActionEmbedding(nn.Module):
    """Embedding layer for trajectory states, actions, returns, and timesteps."""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        embed_dim: int,
        max_seq_len: int,
        discrete_actions: bool = True,
        return_dim: int = 1
    ):
        """
        Args:
            state_dim: Dimension of state features
            action_dim: Dimension of action space
            embed_dim: Target embedding dimension
            max_seq_len: Maximum sequence length
            discrete_actions: Whether actions are discrete
            return_dim: Dimension of returns-to-go per timestep
        """
        super().__init__()
        self.max_seq_len = max_seq_len
        self.return_dim = return_dim
        
        # State embedding
        self.state_embedding = nn.Linear(state_dim, embed_dim)
        
        # Action embedding
        if discrete_actions:
            self.action_embedding = nn.Embedding(action_dim, embed_dim)
        else:
            self.action_embedding = nn.Linear(action_dim, embed_dim)

        # Return-to-go and explicit timestep embeddings
        self.return_embedding = nn.Linear(return_dim, embed_dim)
        self.timestep_embedding = nn.Embedding(max_seq_len, embed_dim)
            
        # Layer normalization
        self.layer_norm = nn.LayerNorm(embed_dim)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(embed_dim, max_seq_len)
        
    def forward(
        self,
        states: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        returns_to_go: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            states: State tensor of shape (batch_size, seq_len, state_dim)
            actions: Action tensor of shape (batch_size, seq_len) for discrete
                    or (batch_size, seq_len, action_dim) for continuous
            returns_to_go: Optional return-to-go tensor of shape (batch_size, seq_len)
                    or (batch_size, seq_len, return_dim)
            timesteps: Optional environment timestep indices of shape (batch_size, seq_len)
        Returns:
            Combined embedded tensor of shape (batch_size, seq_len, embed_dim)
        """
        # Embed states
        state_embeddings = self.state_embedding(states)
        
        # Combine with actions if provided
        if actions is not None:
            action_embeddings = self.action_embedding(actions)
            embeddings = state_embeddings + action_embeddings
        else:
            embeddings = state_embeddings

        if returns_to_go is not None:
            if returns_to_go.shape[:2] != states.shape[:2]:
                raise ValueError(
                    "returns_to_go must match states on batch and sequence dimensions"
                )
            if returns_to_go.dim() not in (states.dim() - 1, states.dim()):
                raise ValueError(
                    "returns_to_go must have shape (batch_size, seq_len) "
                    "or (batch_size, seq_len, return_dim)"
                )
            if returns_to_go.dim() == states.dim() - 1:
                returns_to_go = returns_to_go.unsqueeze(-1)
            if returns_to_go.size(-1) != self.return_dim:
                raise ValueError(
                    f"returns_to_go last dimension must be {self.return_dim}, "
                    f"got {returns_to_go.size(-1)}"
                )
            returns_to_go = returns_to_go.to(device=states.device, dtype=states.dtype)
            embeddings = embeddings + self.return_embedding(returns_to_go)
            
        # Apply layer norm and either explicit timestep or default positional encoding.
        embeddings = self.layer_norm(embeddings)
        if timesteps is not None:
            if timesteps.shape != states.shape[:2]:
                raise ValueError("timesteps must have shape (batch_size, seq_len)")
            timesteps = timesteps.to(device=states.device, dtype=torch.long)
            if (timesteps < 0).any() or (timesteps >= self.max_seq_len).any():
                raise ValueError(f"timesteps must be in [0, {self.max_seq_len})")
            embeddings = embeddings + self.timestep_embedding(timesteps)
        else:
            embeddings = self.pos_encoding(embeddings)
        
        return embeddings 
