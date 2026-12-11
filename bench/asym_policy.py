"""Asymmetric actor-critic policy for Stable-Baselines3 PPO.

The env's observation is [16 camera-only features | 6 privileged ground-truth features]
(grab_env.ACTOR_DIM, grab_env.PRIV_DIM). The ACTOR network reads only the camera slice,
so the trained policy can run on the robot with cameras alone. The CRITIC (value
function, used only during training) reads everything, which gives PPO a better
baseline for credit assignment: it knows whether the box is really in the trunk.

Kept in its own small module (no simulator imports) because SB3 checkpoints refer to
this class by name: loading a checkpoint only needs `import asym_policy`.
"""
import torch as th
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy

ACTOR_DIM = 16                                     # must match grab_env.ACTOR_DIM (asserted in the tests)


class AsymmetricExtractor(nn.Module):
    """Actor MLP on obs[:, :ACTOR_DIM]; critic MLP on the full obs."""

    def __init__(self, feature_dim, pi=(64, 64), vf=(64, 64), activation_fn=nn.Tanh, actor_dim=ACTOR_DIM):
        super().__init__()
        self.actor_dim = actor_dim

        def mlp(n_in, sizes):
            layers = []
            for n in sizes:
                layers += [nn.Linear(n_in, n), activation_fn()]
                n_in = n
            return nn.Sequential(*layers), n_in

        self.policy_net, self.latent_dim_pi = mlp(actor_dim, pi)
        self.value_net, self.latent_dim_vf = mlp(feature_dim, vf)

    def forward(self, features):
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features):
        return self.policy_net(features[:, :self.actor_dim])

    def forward_critic(self, features):
        return self.value_net(features)


class AsymmetricPolicy(ActorCriticPolicy):
    """ActorCriticPolicy whose actor sees only the camera features.

    policy_kwargs: pi_arch, vf_arch (hidden sizes), actor_dim, plus the usual
    ActorCriticPolicy kwargs (log_std_init, ortho_init, ...).
    """

    def __init__(self, *args, pi_arch=(64, 64), vf_arch=(64, 64), actor_dim=ACTOR_DIM, **kwargs):
        self._pi_arch, self._vf_arch, self._actor_dim = tuple(pi_arch), tuple(vf_arch), actor_dim
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self):
        self.mlp_extractor = AsymmetricExtractor(self.features_dim, self._pi_arch, self._vf_arch,
                                                 self.activation_fn, self._actor_dim)

    def _get_constructor_parameters(self):
        data = super()._get_constructor_parameters()
        data.update(pi_arch=self._pi_arch, vf_arch=self._vf_arch, actor_dim=self._actor_dim)
        return data

    def camera_only_action(self, camera_obs, deterministic=True):
        """Action from the 16 camera features alone (privileged slots zero-filled; the actor ignores them)."""
        obs = th.zeros((1, self.observation_space.shape[0]), dtype=th.float32, device=self.device)
        obs[0, :self._actor_dim] = th.as_tensor(camera_obs, dtype=th.float32, device=self.device)
        with th.no_grad():
            act = self._predict(obs, deterministic=deterministic)
        return act.cpu().numpy()[0]
