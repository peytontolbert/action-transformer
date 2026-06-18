# Deriving ActionTransformer From a PyTorch Transformer

This project keeps the same core computation as a normal Transformer encoder: embed a sequence, add position information, apply masked self-attention and feed-forward layers, then project the hidden states into task-specific outputs.

The main change is what a "token" means. In a language model, a token is usually a word-piece id. In `ActionTransformer`, each token is a timestep from a trajectory: state features, optionally paired with the action that was taken at that timestep.

## 1. Start With a Normal Transformer Encoder

A minimal PyTorch encoder usually looks like this:

```python
import torch
import torch.nn as nn

batch_size = 8
seq_len = 20
vocab_size = 1000
embed_dim = 128
num_heads = 4
hidden_dim = 256
num_layers = 2

tokens = torch.randint(0, vocab_size, (batch_size, seq_len))

token_embedding = nn.Embedding(vocab_size, embed_dim)
position_embedding = nn.Embedding(seq_len, embed_dim)

positions = torch.arange(seq_len).expand(batch_size, seq_len)
x = token_embedding(tokens) + position_embedding(positions)

encoder_layer = nn.TransformerEncoderLayer(
    d_model=embed_dim,
    nhead=num_heads,
    dim_feedforward=hidden_dim,
    batch_first=True,
)
encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

hidden = encoder(x)
logits = nn.Linear(embed_dim, vocab_size)(hidden)
```

The shape flow is:

```text
token ids                  (batch, seq)
embeddings                 (batch, seq, embed_dim)
transformer hidden states  (batch, seq, embed_dim)
output logits              (batch, seq, vocab_size)
```

## 2. Replace Word Tokens With Trajectory Tokens

For reinforcement learning and behavior modeling, the sequence is not text. It is a trajectory:

```text
(RTG_0, state_0, action_0, timestep_0),
(RTG_1, state_1, action_1, timestep_1),
...
(RTG_t, state_t, action_t, timestep_t)
```

The equivalent of token embedding becomes state-action embedding:

```python
state_embedding = nn.Linear(state_dim, embed_dim)
action_embedding = nn.Embedding(action_dim, embed_dim)  # discrete actions

state_embeddings = state_embedding(states)
action_embeddings = action_embedding(actions)
x = state_embeddings + action_embeddings
```

For continuous actions, the action embedding is a linear projection instead:

```python
action_embedding = nn.Linear(action_dim, embed_dim)
```

In this repo, that logic lives in `action_transformer.models.embeddings.StateActionEmbedding`. It also applies layer normalization and positional encoding:

```text
states                     (batch, seq, state_dim)
actions, discrete          (batch, seq)
actions, continuous        (batch, seq, action_dim)
returns_to_go              (batch, seq) or (batch, seq, return_dim)
timesteps                  (batch, seq)
state-action embeddings    (batch, seq, embed_dim)
```

When `timesteps` are supplied, the model uses a learned environment-timestep embedding. When they are omitted, it falls back to the default sequence-position encoding so existing callers keep working.

Returns-to-go are embedded with a linear projection and added to the same trajectory token. This makes the model conditional: it can learn different actions for the same state history depending on the desired future return.

## 3. Use a Causal Mask

For action prediction, timestep `t` should not attend to future timesteps. The model should see only the trajectory prefix:

```text
state_0, action_0, ..., state_t
```

That is the same idea as autoregressive masking in language models. A causal mask is a lower-triangular attention mask:

```text
query t can attend to keys <= t
query t cannot attend to keys > t
```

This repo creates that mask with `action_transformer.utils.masking.create_causal_mask` and combines it with padding masks for variable-length sequences.

## 4. Keep the Transformer Body

After embedding and masking, the transformer body is still normal self-attention plus feed-forward layers:

```text
embedded trajectory
  -> multi-head self-attention
  -> residual connection
  -> layer normalization
  -> feed-forward network
  -> residual connection
  -> layer normalization
```

The repo implements this in `action_transformer.models.transformer.TransformerEncoder`. It mirrors the structure of `torch.nn.TransformerEncoder`, but keeps the attention implementation local so masks and outputs are easy to customize for RL sequence shapes.

## 5. Swap the Language-Model Head for RL Heads

A text transformer usually projects hidden states back to vocabulary logits:

```python
logits = nn.Linear(embed_dim, vocab_size)(hidden)
```

`ActionTransformer` projects hidden states to action predictions and value predictions:

```python
action_logits = nn.Linear(embed_dim, action_dim)(hidden)
values = nn.Linear(embed_dim, 1)(hidden).squeeze(-1)
```

For continuous actions, it predicts Gaussian parameters:

```python
action_mean = nn.Linear(embed_dim, action_dim)(hidden)
action_log_std = nn.Linear(embed_dim, action_dim)(hidden)
```

The output shape becomes:

```text
discrete action logits     (batch, seq, action_dim)
continuous action params   (batch, seq, 2 * action_dim)
values                     (batch, seq)
```

## 6. The Full Single-Agent Mapping

| Normal Transformer | ActionTransformer |
| --- | --- |
| token ids | state vectors plus optional actions |
| token embedding | linear state projection |
| word-piece action space | discrete or continuous environment action space |
| positional embedding | explicit environment timestep embedding, with positional fallback |
| optional prompt/control token | returns-to-go conditioning |
| causal attention mask | causal trajectory mask |
| vocabulary logits | action logits or continuous action parameters |
| language modeling loss | action prediction loss plus value loss |

The implementation path is:

```text
ActionTransformer.forward
  -> StateActionEmbedding(states, actions, returns_to_go, timesteps)
  -> causal/padding attention mask
  -> TransformerEncoder
  -> action head
  -> value head
```

## 7. Multi-Agent Extension

`MultiAgentTransformer` applies the same derivation twice:

1. A temporal transformer processes each agent's trajectory over time.
2. An agent transformer lets agents attend to other active agents at the same timestep.

The input shape adds an agent axis:

```text
states   (batch, agents, seq, state_dim)
actions  (batch, agents, seq)
mask     (batch, agents)
```

The model flattens `(batch, agents)` while running the temporal transformer, then reshapes to `(batch, seq, agents, embed_dim)` for agent-to-agent attention.

## 8. Computing Returns-to-Go

Returns-to-go can be computed directly from reward sequences:

```python
from action_transformer.utils import compute_returns_to_go

rewards = torch.tensor([[1.0, 0.0, 2.0, 3.0]])
returns_to_go = compute_returns_to_go(rewards)

# tensor([[6., 5., 5., 3.]])
```

Use `gamma < 1.0` for discounted returns:

```python
returns_to_go = compute_returns_to_go(rewards, gamma=0.99)
```

At inference time, a Decision Transformer style loop chooses an initial target return and decreases it by observed rewards after each environment step.

## 9. What This Still Does Not Include

This implementation now has the key trajectory-conditioning inputs used by Decision Transformer-style models: states, actions, returns-to-go, and timesteps. It still does not include a full offline RL training pipeline, environment rollout loop, dataset normalization recipe, or benchmark-specific evaluation harness.
