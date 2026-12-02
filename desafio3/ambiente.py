"""Features temporais: convolução 1D, não imagens nem convolução 2D."""
from collections import deque
import gymnasium as gym
import numpy as np
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

class Historico(gym.Wrapper):
    """Janela causal: 2 canais (posição, velocidade), 8 instantes, último à direita.
    No reset repetimos o estado inicial; nenhuma informação de outro episódio entra.
    Normalização fixa pelo espaço físico; recompensa e dinâmica não são alteradas.
    """
    def __init__(self, env, janela=8):
        super().__init__(env)
        self.janela = janela
        self.historico = deque(maxlen=janela)
        self.observation_space = gym.spaces.Box(-1, 1, (2, janela), dtype=np.float32)
    def normalizar(self, s):
        return (2*(s-self.env.observation_space.low)/(self.env.observation_space.high-self.env.observation_space.low)-1).astype(np.float32)
    def observar(self):
        return np.stack(self.historico, axis=1)
    def reset(self, **kwargs):
        s, info = self.env.reset(**kwargs)
        self.historico.clear()
        for _ in range(self.janela): self.historico.append(self.normalizar(s))
        return self.observar(), info
    def step(self, acao):
        s, r, term, trunc, info = self.env.step(acao)
        self.historico.append(self.normalizar(s))
        return self.observar(), r, term, trunc, info

class FeaturesConv1D(BaseFeaturesExtractor):
    """Filtros aprendidos ao longo do tempo; representação final de 64 features."""
    def __init__(self, observation_space, features_dim=64):
        super().__init__(observation_space, features_dim)
        self.rede = nn.Sequential(nn.Conv1d(2,16,3,padding=1), nn.ReLU(),
                                  nn.Conv1d(16,32,3,padding=1), nn.ReLU(), nn.Flatten(),
                                  nn.Linear(32*observation_space.shape[1], features_dim), nn.ReLU())
    def forward(self, observations):
        return self.rede(observations)

def criar_env(render_mode=None):
    return Historico(gym.make('MountainCar-v0', render_mode=render_mode))
