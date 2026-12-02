"""Verifica dependências, arquivos e a observação da CNN antes da apresentação."""
from pathlib import Path
import sys,torch,gymnasium,stable_baselines3
from ambiente import criar_env,FeaturesConv1D
print('Python:',sys.version.split()[0]);print('Torch:',torch.__version__)
print('Gymnasium:',gymnasium.__version__);print('SB3:',stable_baselines3.__version__)
env=criar_env();s,_=env.reset(seed=42)
assert s.shape==(2,8);assert env.observation_space.contains(s)
net=FeaturesConv1D(env.observation_space);out=net(torch.as_tensor(s).unsqueeze(0))
assert out.shape==(1,64)
print('Observacao: 2 canais x 8 instantes. Features:',out.shape[-1]);env.close()
for p in [Path('../desafio2/runs/meu_treino/melhor_modelo.pt'),Path('runs/referencia_ppo/melhor_modelo.zip')]:
 print('OK' if p.is_file() else 'AUSENTE',p)
print('Verificacao de ambiente concluida.')
