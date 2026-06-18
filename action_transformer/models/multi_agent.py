import torch
import torch.nn as nn
from typing import Optional, Tuple

from .embeddings import StateActionEmbedding
from .transformer import TransformerEncoder
from ..utils.masking import combine_masks, create_causal_mask, create_padding_mask
from ..losses.action_losses import ActionPredictionLoss

class AgentEmbedding(nn.Module):
    """Embedding layer for agent identities."""
    
    def __init__(self, num_agents: int, embed_dim: int):
        """
        Args:
            num_agents: Maximum number of agents
            embed_dim: Embedding dimension
        """
        super().__init__()
        self.agent_embedding = nn.Embedding(num_agents, embed_dim)
        
    def forward(self, agent_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            agent_ids: Tensor of agent IDs of shape (batch_size, num_agents)
            
        Returns:
            Agent embeddings of shape (batch_size, num_agents, embed_dim)
        """
        return self.agent_embedding(agent_ids)

class MultiAgentTransformer(nn.Module):
    """Multi-agent transformer for decentralized execution with centralized training."""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        embed_dim: int,
        num_layers: int,
        num_heads: int,
        hidden_dim: int,
        max_seq_len: int,
        max_num_agents: int,
        discrete_actions: bool = True,
        dropout: float = 0.1,
        return_dim: int = 1
    ):
        """
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            embed_dim: Dimension of embeddings
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            hidden_dim: Dimension of feed-forward network
            max_seq_len: Maximum sequence length
            max_num_agents: Maximum number of agents
            discrete_actions: Whether actions are discrete
            dropout: Dropout probability
            return_dim: Dimension of returns-to-go per timestep
        """
        super().__init__()
        
        # Store parameters
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.embed_dim = embed_dim
        self.discrete_actions = discrete_actions
        self.num_heads = num_heads
        
        # Create embeddings
        self.embeddings = StateActionEmbedding(
            state_dim=state_dim,
            action_dim=action_dim,
            embed_dim=embed_dim,
            max_seq_len=max_seq_len,
            discrete_actions=discrete_actions,
            return_dim=return_dim
        )
        self.state_embedding = self.embeddings.state_embedding
        self.action_embedding = self.embeddings.action_embedding
        
        # Agent embedding
        self.agent_embedding = AgentEmbedding(max_num_agents, embed_dim)
        
        # Temporal transformer (processes each agent's sequence)
        self.temporal_transformer = TransformerEncoder(
            embed_dim=embed_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            hidden_dim=hidden_dim,
            dropout=dropout
        )
        
        # Agent transformer (processes interactions between agents)
        self.agent_transformer = TransformerEncoder(
            embed_dim=embed_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            hidden_dim=hidden_dim,
            dropout=dropout
        )
        
        # Output heads
        if discrete_actions:
            self.action_head = nn.Linear(embed_dim, action_dim)
        else:
            # For continuous actions, output mean and log std
            self.action_mean = nn.Linear(embed_dim, action_dim)
            self.action_log_std = nn.Linear(embed_dim, action_dim)
        
        self.value_head = nn.Linear(embed_dim, 1)
        
        # Initialize loss function
        self.action_loss_fn = ActionPredictionLoss(discrete_actions)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize the weights."""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
    
    def forward(
        self,
        states: torch.Tensor,
        agent_ids: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
        agent_mask: Optional[torch.Tensor] = None,
        returns_to_go: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass of multi-agent transformer.
        
        Args:
            states: State tensor of shape (batch_size, num_agents, seq_len, state_dim)
            agent_ids: Agent IDs of shape (batch_size, num_agents)
            actions: Optional action tensor
            seq_lens: Optional sequence lengths of shape (batch_size, num_agents)
            agent_mask: Optional mask of shape (batch_size, num_agents)
            returns_to_go: Optional returns-to-go tensor of shape
                (batch_size, seq_len), (batch_size, num_agents, seq_len), or
                (batch_size, num_agents, seq_len, return_dim)
            timesteps: Optional timestep indices of shape (batch_size, seq_len)
                or (batch_size, num_agents, seq_len)
        """
        batch_size, num_agents, seq_len, _ = states.shape
        device = states.device
        
        # Create attention masks
        agent_ids = agent_ids.to(device=device)
        if agent_mask is None:
            agent_mask = torch.ones(batch_size, num_agents, dtype=torch.bool, device=device)
        else:
            agent_mask = agent_mask.to(device=device, dtype=torch.bool)
            
        # Create temporal attention mask
        causal_mask = create_causal_mask(seq_len, device=device)
        if seq_lens is not None:
            seq_lens = seq_lens.to(device=device)
            temporal_valid = create_padding_mask(seq_lens.reshape(-1), seq_len).view(
                batch_size,
                num_agents,
                seq_len
            )
            flat_temporal_mask = combine_masks(
                temporal_valid.reshape(batch_size * num_agents, seq_len),
                causal_mask
            )
        else:
            temporal_valid = torch.ones(
                batch_size,
                num_agents,
                seq_len,
                dtype=torch.bool,
                device=device
            )
            flat_temporal_mask = causal_mask.unsqueeze(0).expand(
                batch_size * num_agents,
                -1,
                -1
            )
        temporal_mask = flat_temporal_mask.unsqueeze(1).expand(
            -1,
            self.num_heads,
            -1,
            -1
        )
        
        # Process states and actions
        flat_states = states.reshape(batch_size * num_agents, seq_len, self.state_dim)
        if actions is not None:
            if self.discrete_actions:
                flat_actions = actions.reshape(batch_size * num_agents, seq_len)
            else:
                flat_actions = actions.reshape(
                    batch_size * num_agents,
                    seq_len,
                    self.action_dim
                )
        else:
            flat_actions = None

        flat_returns_to_go = None
        if returns_to_go is not None:
            returns_to_go = returns_to_go.to(device=device, dtype=states.dtype)
            if returns_to_go.dim() == 2:
                returns_to_go = returns_to_go.unsqueeze(1).expand(-1, num_agents, -1)
            if returns_to_go.shape[:3] != (batch_size, num_agents, seq_len):
                raise ValueError(
                    "returns_to_go must match (batch_size, num_agents, seq_len) "
                    "or broadcast from (batch_size, seq_len)"
                )
            if returns_to_go.dim() == 3:
                flat_returns_to_go = returns_to_go.reshape(batch_size * num_agents, seq_len)
            elif returns_to_go.dim() == 4:
                flat_returns_to_go = returns_to_go.reshape(
                    batch_size * num_agents,
                    seq_len,
                    returns_to_go.size(-1)
                )
            else:
                raise ValueError("returns_to_go must be 2D, 3D, or 4D")

        flat_timesteps = None
        if timesteps is not None:
            timesteps = timesteps.to(device=device, dtype=torch.long)
            if timesteps.dim() == 2:
                timesteps = timesteps.unsqueeze(1).expand(-1, num_agents, -1)
            if timesteps.shape != (batch_size, num_agents, seq_len):
                raise ValueError(
                    "timesteps must match (batch_size, num_agents, seq_len) "
                    "or broadcast from (batch_size, seq_len)"
                )
            flat_timesteps = timesteps.reshape(batch_size * num_agents, seq_len)

        hidden = self.embeddings(
            flat_states,
            flat_actions,
            returns_to_go=flat_returns_to_go,
            timesteps=flat_timesteps
        )
        hidden = hidden.view(batch_size, num_agents, seq_len, self.embed_dim)
            
        # Add agent embeddings
        agent_embeds = self.agent_embedding(agent_ids)  # (batch_size, num_agents, embed_dim)
        hidden = hidden + agent_embeds.unsqueeze(2)  # Add to each timestep
        
        # Apply agent mask to embeddings
        hidden = hidden * agent_mask.unsqueeze(-1).unsqueeze(-1)
        
        # First apply temporal transformer to each agent's sequence
        temporal_hidden = hidden.view(batch_size * num_agents, seq_len, self.embed_dim)
        temporal_hidden = self.temporal_transformer(temporal_hidden, temporal_mask)
        temporal_hidden = temporal_hidden.view(batch_size, num_agents, seq_len, self.embed_dim)
        
        # Then apply agent transformer
        agent_hidden = temporal_hidden.transpose(1, 2)  # (batch_size, seq_len, num_agents, embed_dim)
        agent_hidden = agent_hidden.reshape(batch_size * seq_len, num_agents, self.embed_dim)
        
        # Build masks in the same batch-major, timestep-minor order as agent_hidden.
        timestep_agent_mask = (
            agent_mask.unsqueeze(1) & temporal_valid.transpose(1, 2)
        )  # (batch_size, seq_len, num_agents)
        agent_attn_mask = (
            timestep_agent_mask.unsqueeze(-1) & timestep_agent_mask.unsqueeze(-2)
        )  # (batch_size, seq_len, num_agents, num_agents)
        agent_attn_mask = agent_attn_mask.reshape(
            batch_size * seq_len,
            num_agents,
            num_agents
        )
        agent_attn_mask = agent_attn_mask.unsqueeze(1).expand(
            -1,
            self.num_heads,
            -1,
            -1
        )
        
        # Apply agent transformer with proper masking
        agent_hidden = self.agent_transformer(agent_hidden, agent_attn_mask)
        agent_hidden = agent_hidden.view(batch_size, seq_len, num_agents, self.embed_dim)
        agent_hidden = agent_hidden.transpose(1, 2)  # (batch_size, num_agents, seq_len, embed_dim)
        
        # Predict next actions and values
        output_mask = agent_mask.unsqueeze(-1) & temporal_valid
        if self.discrete_actions:
            action_preds = self.action_head(agent_hidden)
            action_preds = action_preds.masked_fill(~output_mask.unsqueeze(-1), 0.0)
        else:
            action_mean = self.action_mean(agent_hidden)
            action_preds = action_mean * output_mask.unsqueeze(-1)
        
        values = self.value_head(agent_hidden).squeeze(-1)
        
        # Apply agent mask to outputs
        values = values * output_mask
        agent_hidden = agent_hidden * output_mask.unsqueeze(-1)
        
        return action_preds, values, agent_hidden
    
    def compute_loss(
        self,
        pred_actions: torch.Tensor,
        target_actions: torch.Tensor,
        pred_values: torch.Tensor,
        target_values: torch.Tensor,
        hidden_states: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        agent_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute losses for actions and values.
        
        Args:
            pred_actions: Predicted actions
            target_actions: Target actions
            pred_values: Predicted values
            target_values: Target values
            hidden_states: Hidden states for computing log_std in continuous case
            mask: Optional temporal mask
            agent_mask: Optional agent mask
            
        Returns:
            Tuple of action loss and value loss
        """
        # Create combined mask from temporal and agent masks
        if agent_mask is not None:
            # Expand agent mask to match sequence dimension
            agent_mask = agent_mask.unsqueeze(-1).expand(-1, -1, pred_actions.size(2))  # (batch_size, num_agents, seq_len)
            if mask is not None:
                # Combine with temporal mask
                mask = mask & agent_mask
            else:
                mask = agent_mask
                
            # Ensure at least one agent is active
            if mask.sum() == 0:
                zero = pred_actions.sum() * 0.0
                return zero, zero
        
        # Compute action loss
        if self.discrete_actions:
            action_loss = self.action_loss_fn.discrete_action_loss(
                pred_actions, target_actions, mask)
        else:
            # For continuous actions, compute log_std here
            if hidden_states is None:
                raise ValueError("hidden_states is required for continuous action loss")
            action_log_std = self.action_log_std(hidden_states)
            action_preds = torch.cat([pred_actions, action_log_std], dim=-1)
            action_loss = self.action_loss_fn.continuous_action_loss(
                action_preds, target_actions, mask)
            
        # Compute value loss
        value_loss = self.action_loss_fn.value_loss(pred_values, target_values, mask)
        
        return action_loss, value_loss 
