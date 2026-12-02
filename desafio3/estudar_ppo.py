"""Equações didáticas da aula 7. O treino efetivo usa a implementação SB3.
Estas funções pequenas também são testadas; não constituem outro agente treinado.
"""
import numpy as np
import torch

def objetivo_clip(logp_nova,logp_antiga,vantagem,epsilon=.2):
    razao=torch.exp(logp_nova-logp_antiga)
    return torch.minimum(razao*vantagem,torch.clamp(razao,1-epsilon,1+epsilon)*vantagem).mean()

def gae(rewards,values,next_values,terminated,episode_end,gamma=.99,lam=.98):
    # Terminal físico: V seguinte zero. Timeout: V seguinte preservado,
    # mas a recursão NÃO atravessa o reset para o episódio seguinte.
    adv=np.zeros_like(rewards,dtype=float);acc=0.0
    for t in reversed(range(len(rewards))):
        delta=rewards[t]+gamma*(1-terminated[t])*next_values[t]-values[t]
        acc=delta+gamma*lam*(1-episode_end[t])*acc
        adv[t]=acc
    return adv,adv+values
