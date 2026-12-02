# Desafio 3: PPO com convolução temporal versus DQN

MountainCar-v0, Python 3.12, PyTorch e Stable-Baselines3 2.7.1.
A entrada do PPO contém os últimos oito pares de posição e velocidade. Duas camadas Conv1D extraem features ao longo do tempo. Não usa câmera nem imagens.

**Atenção ao método:** o PPO do zero foi executado e não resolveu a tarefa nesta configuração. O agente funcional usa inicialização por imitação do DQN, seguida de treinamento PPO. Os dois experimentos aparecem nos gráficos. A versão funcional não é PPO independente do DQN.

O DQN é o modelo original de `../desafio2/runs/meu_treino`, recuperado do repositório de Gustavo. O treino PPO de referência foi executado no ambiente de assistência e pode ser reproduzido no computador do aluno. Consulte `PROVENIENCIA.md` para resultados e tentativas.

Leia `GUIA_COMPLETO.md` ou `GUIA_COMPLETO.pdf`. Os comandos partem desta pasta.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verificar.py
.\.venv\Scripts\python.exe demonstrar_ppo.py
```

Para executar um treinamento novo e gerar suas saídas:

```powershell
.\.venv\Scripts\python.exe treinar_ppo.py --saida runs/meu_ppo --passos 250000 --seed 42 --imitar-dqn ../desafio2/runs/meu_treino/melhor_modelo.pt
.\.venv\Scripts\python.exe comparar.py --ppo runs/meu_ppo --saida resultados_meu_ppo
.\.venv\Scripts\python.exe graficos.py --ppo runs/meu_ppo --resultados resultados_meu_ppo
.\.venv\Scripts\python.exe demonstrar_ppo.py --modelo runs/meu_ppo/melhor_modelo.zip --video resultados_meu_ppo/demonstracao.mp4
```

Não existe necessidade de ativar o venv. Use o terminal, não o botão Code Runner.

## Arquivos
- `ambiente.py`: janela causal, normalização e extrator Conv1D próprio.
- `treinar_ppo.py`: integração PPO-Clip/GAE, validação e salvamento.
- `estudar_ppo.py`: equações didáticas de clipping/GAE. O treino chama SB3, não essas funções.
- `comparar.py`: testes pareados e estatísticas.
- `graficos.py`: curvas, variabilidade, PDF dos slides, falas e resultados numéricos.
- `demonstrar_ppo.py`: janela e MP4 real.
- `tests/`: clipping, GAE, causalidade/reset e gradientes da CNN.

## Limites da comparação
São implementações completas diferentes, não isolamento causal de PPO versus DQN. O PPO usa histórico, CNN, recompensa normalizada durante o treino e demonstrações do DQN antes do PPO (e orçamento maior no controle do zero). DQN usa MLP/estado atual/recompensa bruta. Ambos são avaliados com -1 por passo, limite 200, seeds 20000–20099 e sem aprender. Variação entre episódios não mede variação entre novas execuções de treinamento. A normalização de recompensa não adiciona bônus e não modifica as recompensas registradas/evaluadas.

## Fontes
- Prof. Marcelo Keese Albertini, UFU, Aula 7, PPO e GAE (versão enviada pelo aluno).
- https://arxiv.org/abs/1707.06347
- https://stable-baselines3.readthedocs.io/en/v2.7.1/modules/ppo.html
- https://stable-baselines3.readthedocs.io/en/v2.7.1/guide/custom_policy.html
- https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml (ponto de partida dos hiperparâmetros)
