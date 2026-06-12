"""Demonstrate Flax-to-PyTorch recurrent actor/critic weight transfer."""

import functools
import math

import distrax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import torch
import torch.nn as tnn
import torch.nn.functional as F
from flax.linen.initializers import constant, orthogonal
from torch.distributions import Independent, Normal

# Flax reference models.


class ScannedRNN(nn.Module):
    """Minimal Flax GRU wrapper matching the recurrent policy checkpoint structure."""

    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry, x):
        """Apply the module to the provided inputs."""
        rnn_state = carry
        ins, resets = x
        rnn_state = jnp.where(
            resets[:, np.newaxis],
            self.initialize_carry(ins.shape[0], ins.shape[1]),
            rnn_state,
        )
        new_rnn_state, y = nn.GRUCell(features=ins.shape[1])(rnn_state, ins)
        return new_rnn_state, y

    @staticmethod
    def initialize_carry(batch_size, hidden_size):
        """Create an initial recurrent hidden state with the requested batch shape."""
        cell = nn.GRUCell(features=hidden_size)
        return cell.initialize_carry(jax.random.PRNGKey(0), (batch_size, hidden_size))


class ActorRNN(nn.Module):
    """Flax recurrent actor network used to demonstrate weight transfer."""

    action_dim: int
    config: dict

    @nn.compact
    def __call__(self, hidden, x):
        """Apply the module to the provided inputs."""
        obs, actions, agent_id, dones = x
        combined = jnp.concatenate((obs, actions, agent_id), axis=-1)
        embedding = nn.Dense(
            self.config["FC_DIM_SIZE"],
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
        )(combined)
        embedding = nn.relu(embedding)

        rnn_in = (embedding, dones)
        hidden, embedding = ScannedRNN()(hidden, rnn_in)  # hidden: final [B,H]; embedding: [T,B,H]

        actor_mean = nn.Dense(
            self.config["GRU_HIDDEN_DIM"],
            kernel_init=orthogonal(2.0),
            bias_init=constant(0.0),
        )(embedding)
        actor_mean = nn.relu(actor_mean)
        actor_mean = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(actor_mean)
        actor_logtstd = self.param("log_std", nn.initializers.zeros, (self.action_dim,))
        pi = distrax.MultivariateNormalDiag(actor_mean, jnp.exp(actor_logtstd))
        return hidden, pi


class CriticRNN(nn.Module):
    """Flax recurrent critic network used to demonstrate weight transfer."""

    config: dict

    @nn.compact
    def __call__(self, hidden, x):
        """Apply the module to the provided inputs."""
        joint_obs, joint_actions, dones = x
        combined = jnp.concatenate((joint_obs, joint_actions), axis=-1)
        embedding = nn.Dense(
            self.config["FC_DIM_SIZE"],
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
        )(combined)
        embedding = nn.relu(embedding)

        rnn_in = (embedding, dones)
        hidden, embedding = ScannedRNN()(hidden, rnn_in)  # hidden: final [B,H]; embedding: [T,B,H]

        critic = nn.Dense(
            self.config["GRU_HIDDEN_DIM"],
            kernel_init=orthogonal(2.0),
            bias_init=constant(0.0),
        )(embedding)
        critic = nn.relu(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(critic)
        return hidden, jnp.squeeze(critic, axis=-1)  # values: [T,B]


# PyTorch equivalent models.


def orthogonal_(layer: tnn.Linear, gain: float):
    """Initialize a PyTorch tensor with an orthogonal matrix and gain."""
    tnn.init.orthogonal_(layer.weight, gain)
    if layer.bias is not None:
        tnn.init.zeros_(layer.bias)


class ScannedGRU(tnn.Module):
    """Time-major GRUCell loop with per-timestep resets."""

    def __init__(self, hidden_size: int):
        """Initialize module layers and recurrent state dimensions."""
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = tnn.GRUCell(input_size=hidden_size, hidden_size=hidden_size)

    @torch.no_grad()
    def initialize_carry(self, batch_size: int, device=None, dtype=None):
        """Create an initial recurrent hidden state with the requested batch shape."""
        return torch.zeros(batch_size, self.hidden_size, device=device, dtype=dtype)

    def forward(self, h0: torch.Tensor, inputs: torch.Tensor, dones: torch.Tensor):
        """
        h0: [B,H]; inputs: [T,B,H]; dones: [T,B] (True where reset occurs)
        returns: h_seq [T,B,H]
        """
        T, B, H = inputs.shape
        h = h0
        hs = []
        zeros = torch.zeros_like(h)
        for t in range(T):
            if dones is not None:
                mask = dones[t].to(dtype=torch.bool).unsqueeze(-1)  # [B,1]
                h = torch.where(mask, zeros, h)
            h = self.cell(inputs[t], h)
            hs.append(h)
        return torch.stack(hs, dim=0)


class ActorRNNTorch(tnn.Module):
    """PyTorch recurrent actor matching the Flax actor layout."""

    def __init__(self, obs_dim: int, act_dim: int, agent_id_dim: int, config: dict):
        """Initialize module layers and recurrent state dimensions."""
        super().__init__()
        self.fc_dim = int(config["FC_DIM_SIZE"])
        self.gru_hidden_dim = int(config["GRU_HIDDEN_DIM"])
        self.action_dim = int(act_dim)
        in_dim = obs_dim + act_dim + agent_id_dim

        self.embed = tnn.Linear(in_dim, self.fc_dim)
        self.rnn = ScannedGRU(self.fc_dim)
        self.post1 = tnn.Linear(self.fc_dim, self.gru_hidden_dim)
        self.post2 = tnn.Linear(self.gru_hidden_dim, self.action_dim)
        self.log_std = tnn.Parameter(torch.zeros(self.action_dim))

        # Initial weights are overwritten by the transfer step.
        orthogonal_(self.embed, math.sqrt(2.0))
        orthogonal_(self.post1, 2.0)
        orthogonal_(self.post2, 0.01)

    @torch.no_grad()
    def initial_state(self, batch_size: int, device=None, dtype=None):
        """Return a zero-valued recurrent hidden state for a batch."""
        return self.rnn.initialize_carry(batch_size, device=device, dtype=dtype)

    def forward(self, hidden, x):
        """Run a forward pass through the PyTorch recurrent model."""
        obs, actions, agent_id, dones = x  # [T,B,*]
        combined = torch.cat([obs, actions, agent_id], dim=-1)  # [T,B,in_dim]
        emb = F.relu(self.embed(combined))  # [T,B,FC]
        h_seq = self.rnn(hidden, emb, dones)  # [T,B,FC]
        z = F.relu(self.post1(h_seq))  # [T,B,Hmid]
        mean = self.post2(z)  # [T,B,A]
        std = self.log_std.exp().view(1, 1, -1).expand_as(mean)  # [T,B,A]
        dist = Independent(Normal(mean, std), 1)
        return h_seq[-1], dist  # final hidden [B,H], dist over [T,B,A]


class CriticRNNTorch(tnn.Module):
    """PyTorch recurrent critic matching the Flax critic layout."""

    def __init__(self, joint_obs_dim: int, joint_act_dim: int, config: dict):
        """Initialize module layers and recurrent state dimensions."""
        super().__init__()
        self.fc_dim = int(config["FC_DIM_SIZE"])
        self.gru_hidden_dim = int(config["GRU_HIDDEN_DIM"])
        in_dim = joint_obs_dim + joint_act_dim

        self.embed = tnn.Linear(in_dim, self.fc_dim)
        self.rnn = ScannedGRU(self.fc_dim)
        self.post1 = tnn.Linear(self.fc_dim, self.gru_hidden_dim)
        self.post2 = tnn.Linear(self.gru_hidden_dim, 1)

        orthogonal_(self.embed, math.sqrt(2.0))
        orthogonal_(self.post1, 2.0)
        orthogonal_(self.post2, 1.0)

    @torch.no_grad()
    def initial_state(self, batch_size: int, device=None, dtype=None):
        """Return a zero-valued recurrent hidden state for a batch."""
        return self.rnn.initialize_carry(batch_size, device=device, dtype=dtype)

    def forward(self, hidden, x):
        """Run a forward pass through the PyTorch recurrent model."""
        joint_obs, joint_actions, dones = x
        combined = torch.cat([joint_obs, joint_actions], dim=-1)  # [T,B,in_dim]
        emb = F.relu(self.embed(combined))  # [T,B,FC]
        h_seq = self.rnn(hidden, emb, dones)  # [T,B,FC]
        z = F.relu(self.post1(h_seq))
        v = self.post2(z).squeeze(-1)  # [T,B]
        return h_seq[-1], v


# Transfer helpers from Flax to PyTorch.


def _to_torch(x):
    # Convert JAX/NumPy arrays to float32 PyTorch tensors.
    """Convert a JAX/NumPy array to a PyTorch float tensor."""
    return torch.from_numpy(np.array(x)).float()


def load_flax_dense_into_linear(flax_dense: dict, linear: tnn.Linear):
    """Copy Flax Dense parameters into an equivalent PyTorch Linear layer."""
    W = _to_torch(flax_dense["kernel"]).T.contiguous()  # [out,in]
    b = _to_torch(flax_dense.get("bias", np.zeros(linear.out_features)))
    with torch.no_grad():
        linear.weight.copy_(W)
        if linear.bias is not None:
            linear.bias.copy_(b)


def load_flax_grucell_into_torch(flax_gru: dict, gru_cell: tnn.GRUCell):
    """
    Flax GRUCell has 6 Dense sublayers: ir, hr, iz, hz, in, hn
    Torch GRUCell packs gates row-wise in order (r, z, n).
    """
    W_ir = _to_torch(flax_gru["ir"]["kernel"]).T
    W_iz = _to_torch(flax_gru["iz"]["kernel"]).T
    W_in = _to_torch(flax_gru["in"]["kernel"]).T

    W_hr = _to_torch(flax_gru["hr"]["kernel"]).T
    W_hz = _to_torch(flax_gru["hz"]["kernel"]).T
    W_hn = _to_torch(flax_gru["hn"]["kernel"]).T

    b_ir = _to_torch(flax_gru["ir"].get("bias", 0.0))
    b_iz = _to_torch(flax_gru["iz"].get("bias", 0.0))
    b_in = _to_torch(flax_gru["in"].get("bias", 0.0))

    H = W_hr.shape[0]
    b_hr = torch.zeros(H, dtype=W_hr.dtype)
    b_hz = torch.zeros(H, dtype=W_hr.dtype)
    b_hn = _to_torch(flax_gru["hn"].get("bias", torch.zeros(H)))

    with torch.no_grad():
        gru_cell.weight_ih.copy_(torch.cat([W_ir, W_iz, W_in], dim=0))
        gru_cell.weight_hh.copy_(torch.cat([W_hr, W_hz, W_hn], dim=0))
        gru_cell.bias_ih.copy_(torch.cat([b_ir, b_iz, b_in], dim=0))
        gru_cell.bias_hh.copy_(torch.cat([b_hr, b_hz, b_hn], dim=0))


def find_key_with_prefix(d, prefix):
    # Find the first parameter key matching a Flax module prefix.
    """Find the first parameter key whose slash-joined path starts with a prefix."""
    for k in d:
        if k.startswith(prefix):
            return k
    raise KeyError(f"Prefix '{prefix}' not found in keys: {list(d.keys())}")


def load_flax_actor_into_torch(flax_params: dict, actor: ActorRNNTorch):
    # Expected structure:
    # {'Dense_0': {...},
    #  'ScannedRNN_0': {'GRUCell_0': {... six dense ...}},
    #  'Dense_1': {...}, 'Dense_2': {...}, 'log_std': ...}
    """Transfer compatible Flax actor parameters into the PyTorch actor."""
    k_dense0 = find_key_with_prefix(flax_params, "Dense_")
    load_flax_dense_into_linear(flax_params[k_dense0], actor.embed)

    k_scan = find_key_with_prefix(flax_params, "ScannedRNN_")
    k_gru = find_key_with_prefix(flax_params[k_scan], "GRUCell_")
    load_flax_grucell_into_torch(flax_params[k_scan][k_gru], actor.rnn.cell)

    # Find remaining Dense_* layers by sorted module key.
    dense_keys = sorted([k for k in flax_params if k.startswith("Dense_")])
    # dense_keys[0] is the embed layer; the next two are post-MLP layers.
    load_flax_dense_into_linear(flax_params[dense_keys[1]], actor.post1)
    load_flax_dense_into_linear(flax_params[dense_keys[2]], actor.post2)

    with torch.no_grad():
        actor.log_std.copy_(_to_torch(flax_params["log_std"]))


def load_flax_critic_into_torch(flax_params: dict, critic: CriticRNNTorch):
    """Transfer compatible Flax critic parameters into the PyTorch critic."""
    k_dense0 = find_key_with_prefix(flax_params, "Dense_")
    load_flax_dense_into_linear(flax_params[k_dense0], critic.embed)

    k_scan = find_key_with_prefix(flax_params, "ScannedRNN_")
    k_gru = find_key_with_prefix(flax_params[k_scan], "GRUCell_")
    load_flax_grucell_into_torch(flax_params[k_scan][k_gru], critic.rnn.cell)

    dense_keys = sorted([k for k in flax_params if k.startswith("Dense_")])
    load_flax_dense_into_linear(flax_params[dense_keys[1]], critic.post1)
    load_flax_dense_into_linear(flax_params[dense_keys[2]], critic.post2)


# Demo flow: initialize, transfer, compare.


def main():
    # Shapes and configuration.
    """Run the standalone Flax-to-PyTorch transfer demonstration."""
    seed = 100
    key = jax.random.PRNGKey(seed)
    T, B = 5, 3
    obs_dim = 7
    act_dim = 4
    agent_id_dim = 2
    fc_dim = 16
    gru_head_dim = 12  # GRU_HIDDEN_DIM
    cfg = {"FC_DIM_SIZE": fc_dim, "GRU_HIDDEN_DIM": gru_head_dim}

    # Create dummy time-major inputs.
    key, *sub = jax.random.split(key, 7)
    obs = jax.random.normal(sub[0], (T, B, obs_dim))
    acts = jax.random.normal(sub[1], (T, B, act_dim))
    agent_id = jax.random.normal(sub[2], (T, B, agent_id_dim))
    dones = jax.random.bernoulli(sub[3], p=0.2, shape=(T, B))

    joint_obs = jax.random.normal(sub[4], (T, B, obs_dim * 2))  # example joint dims
    joint_acts = jax.random.normal(sub[5], (T, B, act_dim * 2))

    # Initialize Flax model.
    actor_flax = ActorRNN(action_dim=act_dim, config=cfg)
    critic_flax = CriticRNN(config=cfg)

    h0_actor = ScannedRNN.initialize_carry(batch_size=B, hidden_size=fc_dim)
    h0_critic = ScannedRNN.initialize_carry(batch_size=B, hidden_size=fc_dim)

    key, actor_key, critic_key = jax.random.split(key, 3)
    actor_vars = actor_flax.init(actor_key, h0_actor, (obs, acts, agent_id, dones))
    critic_vars = critic_flax.init(critic_key, h0_critic, (joint_obs, joint_acts, dones))

    # Run the Flax forward pass.
    hF_actor, pi_jax = actor_flax.apply(actor_vars, h0_actor, (obs, acts, agent_id, dones))
    hF_critic, v_jax = critic_flax.apply(critic_vars, h0_critic, (joint_obs, joint_acts, dones))
    mu_jax = pi_jax.mean()  # [T,B,A]
    std_jax = pi_jax.stddev()  # [T,B,A]

    # Initialize PyTorch model with matching shapes.
    actor_t = ActorRNNTorch(obs_dim, act_dim, agent_id_dim, cfg)
    critic_t = CriticRNNTorch(joint_obs.shape[-1], joint_acts.shape[-1], cfg)
    h0_actor_t = actor_t.initial_state(B)
    h0_critic_t = critic_t.initial_state(B)

    # Transfer Flax weights to PyTorch.
    load_flax_actor_into_torch(actor_vars["params"], actor_t)
    load_flax_critic_into_torch(critic_vars["params"], critic_t)

    # Run the PyTorch forward pass on the same inputs.
    obs_t = torch.from_numpy(np.array(obs)).float()
    acts_t = torch.from_numpy(np.array(acts)).float()
    agent_id_t = torch.from_numpy(np.array(agent_id)).float()
    dones_t = torch.from_numpy(np.array(dones)).bool()

    joint_obs_t = torch.from_numpy(np.array(joint_obs)).float()
    joint_acts_t = torch.from_numpy(np.array(joint_acts)).float()

    hF_actor_t, dist_t = actor_t(h0_actor_t, (obs_t, acts_t, agent_id_t, dones_t))
    hF_critic_t, v_t = critic_t(h0_critic_t, (joint_obs_t, joint_acts_t, dones_t))

    mu_t = dist_t.mean  # [T,B,A]
    std_t = dist_t.stddev  # [T,B,A]

    # Compare.
    def max_abs(a, b):
        """Return the maximum absolute difference between two tensors."""
        return float(np.max(np.abs(np.array(a) - np.array(b))))

    print("== Actor ==")
    print("Δ final hidden:", max_abs(hF_actor, hF_actor_t))
    print("Δ mean:", max_abs(mu_jax, mu_t))
    print("Δ std :", max_abs(std_jax, std_t))

    print("\n== Critic ==")
    print("Δ final hidden:", max_abs(hF_critic, hF_critic_t))
    print("Δ values:", max_abs(v_jax, v_t))

    # Optional strict assertions use float32 tolerances.
    atol = 1e-5
    assert np.allclose(np.array(hF_actor), np.array(hF_actor_t), atol=atol)
    assert np.allclose(np.array(mu_jax), np.array(mu_t), atol=atol)
    assert np.allclose(np.array(std_jax), np.array(std_t), atol=atol)

    assert np.allclose(np.array(hF_critic), np.array(hF_critic_t), atol=atol)
    assert np.allclose(np.array(v_jax), np.array(v_t), atol=atol)

    print("\nAll checks passed ✔")


if __name__ == "__main__":
    main()
