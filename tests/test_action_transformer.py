import torch
from action_transformer.models import ActionTransformer, StateActionEmbedding
from action_transformer.losses import ActionPredictionLoss

def test_discrete_action_transformer():
    """Test ActionTransformer with discrete actions."""
    
    # Model parameters
    state_dim = 64
    action_dim = 10
    embed_dim = 128
    num_layers = 2
    num_heads = 4
    hidden_dim = 256
    max_seq_len = 50
    batch_size = 8
    seq_len = 20
    
    # Create model
    model = ActionTransformer(
        state_dim=state_dim,
        action_dim=action_dim,
        embed_dim=embed_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        hidden_dim=hidden_dim,
        max_seq_len=max_seq_len,
        discrete_actions=True
    )
    
    # Create dummy inputs
    states = torch.randn(batch_size, seq_len, state_dim)
    actions = torch.randint(0, action_dim, (batch_size, seq_len))
    seq_lens = torch.full((batch_size,), seq_len, dtype=torch.long)
    
    # Test forward pass
    action_preds, values = model(states, actions, seq_lens)
    assert action_preds.shape == (batch_size, seq_len, action_dim)
    assert values.shape == (batch_size, seq_len)
    
    # Test loss computation
    action_loss, value_loss = model.compute_loss(
        action_preds,
        actions,
        values,
        torch.randn_like(values)
    )
    assert isinstance(action_loss, torch.Tensor)
    assert isinstance(value_loss, torch.Tensor)
    
    # Test action prediction
    pred_actions = model.predict_action(states)
    assert pred_actions.shape == (batch_size,)
    assert (pred_actions >= 0).all() and (pred_actions < action_dim).all()

def test_continuous_action_transformer():
    """Test ActionTransformer with continuous actions."""
    
    # Model parameters
    state_dim = 64
    action_dim = 6
    embed_dim = 128
    num_layers = 2
    num_heads = 4
    hidden_dim = 256
    max_seq_len = 50
    batch_size = 8
    seq_len = 20
    
    # Create model
    model = ActionTransformer(
        state_dim=state_dim,
        action_dim=action_dim,
        embed_dim=embed_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        hidden_dim=hidden_dim,
        max_seq_len=max_seq_len,
        discrete_actions=False
    )
    
    # Create dummy inputs
    states = torch.randn(batch_size, seq_len, state_dim)
    actions = torch.randn(batch_size, seq_len, action_dim)
    seq_lens = torch.full((batch_size,), seq_len, dtype=torch.long)
    
    # Test forward pass
    action_preds, values = model(states, actions, seq_lens)
    assert action_preds.shape == (batch_size, seq_len, 2 * action_dim)
    assert values.shape == (batch_size, seq_len)
    
    # Test loss computation
    action_loss, value_loss = model.compute_loss(
        action_preds,
        actions,
        values,
        torch.randn_like(values)
    )
    assert isinstance(action_loss, torch.Tensor)
    assert isinstance(value_loss, torch.Tensor)
    
    # Test action prediction
    pred_actions = model.predict_action(states)
    assert pred_actions.shape == (batch_size, action_dim) 


def test_discrete_action_loss_uses_logits():
    """Discrete action loss should be non-negative cross entropy over logits."""
    logits = torch.tensor([[[2.0, 0.0]]])
    targets = torch.tensor([[0]])

    loss = ActionPredictionLoss().discrete_action_loss(logits, targets)

    assert torch.allclose(loss, torch.nn.functional.cross_entropy(logits.view(-1, 2), targets.view(-1)))
    assert loss >= 0


def test_discrete_action_loss_masks_invalid_tokens():
    """Masked logits should not contribute to the discrete action loss."""
    logits = torch.tensor([[[2.0, 0.0], [-100.0, 100.0]]])
    targets = torch.tensor([[0, 0]])
    mask = torch.tensor([[True, False]])

    loss = ActionPredictionLoss().discrete_action_loss(logits, targets, mask)
    expected = torch.nn.functional.cross_entropy(logits[:, :1].reshape(-1, 2), targets[:, :1].reshape(-1))

    assert torch.allclose(loss, expected)


def test_action_transformer_uses_positional_embeddings():
    """Identical states at different timesteps should receive different embeddings."""
    model = ActionTransformer(
        state_dim=4,
        action_dim=3,
        embed_dim=8,
        num_layers=1,
        num_heads=2,
        hidden_dim=16,
        max_seq_len=4,
        discrete_actions=True,
        dropout=0.0
    )
    states = torch.zeros(1, 4, 4)

    embeddings = model.embeddings(states)

    assert not torch.allclose(embeddings[:, 0], embeddings[:, 1])


def test_state_action_embedding_uses_returns_to_go_and_timesteps():
    embedding = StateActionEmbedding(
        state_dim=4,
        action_dim=3,
        embed_dim=8,
        max_seq_len=6,
        discrete_actions=True
    )
    states = torch.zeros(1, 3, 4)
    actions = torch.zeros(1, 3, dtype=torch.long)
    timesteps = torch.tensor([[0, 1, 2]])

    base = embedding(
        states,
        actions,
        returns_to_go=torch.zeros(1, 3),
        timesteps=timesteps
    )
    different_return = embedding(
        states,
        actions,
        returns_to_go=torch.ones(1, 3),
        timesteps=timesteps
    )
    different_timestep = embedding(
        states,
        actions,
        returns_to_go=torch.zeros(1, 3),
        timesteps=timesteps + 1
    )

    assert not torch.allclose(base, different_return)
    assert not torch.allclose(base, different_timestep)


def test_action_transformer_accepts_returns_to_go_and_timesteps():
    model = ActionTransformer(
        state_dim=4,
        action_dim=3,
        embed_dim=8,
        num_layers=1,
        num_heads=2,
        hidden_dim=16,
        max_seq_len=6,
        discrete_actions=True,
        dropout=0.0
    )
    states = torch.randn(2, 4, 4)
    actions = torch.randint(0, 3, (2, 4))
    returns_to_go = torch.randn(2, 4)
    timesteps = torch.arange(4).expand(2, -1)

    action_preds, values = model(
        states,
        actions,
        returns_to_go=returns_to_go,
        timesteps=timesteps
    )
    pred_actions = model.predict_action(
        states,
        returns_to_go=returns_to_go,
        timesteps=timesteps
    )

    assert action_preds.shape == (2, 4, 3)
    assert values.shape == (2, 4)
    assert pred_actions.shape == (2,)
