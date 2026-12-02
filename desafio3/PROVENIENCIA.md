# Proveniência e resultados executados

Origem DQN: https://github.com/devgmarques/IA_Projeto-MountainCar
Commit consultado: 0725a66671e52222218026508716d09d9ea56170.
Pasta: desafio2/runs/meu_treino. SHA256 do modelo: c03e4d8722e631b6bdc9d534c9990841b26f0a04a138db0004db448bc3bff9fd.
A avaliação reexecutada reproduziu exatamente o retorno médio original (-102,36) e 100/100 sucessos.

PPO executado nesta sessão em Linux, Python 3.12.14, torch 2.5.1+cpu, SB3 2.7.1, Gymnasium 1.2.2.
Não executado no notebook do aluno. Não houve push no GitHub.

## Tentativas preservadas
1. piloto_sem_entropia: 1.000.192 interações, seed 42, coeficiente de entropia 0. Todas as validações ficaram em -200.
2. ppo_do_zero: 1.000.192 interações, seed 42, coeficiente 0,01. Todas as validações ficaram em -200. Este é o controle principal do zero. Empates mantêm o checkpoint inicial (passo 0), e o último modelo treinado também foi salvo.
3. referencia_ppo: inicialização supervisionada com o DQN (100 trajetórias, 10253 interações adicionais e 30 épocas de clonagem), seguida de 250112 interações PPO, seed 42, entropia 0,01. Sem bônus de recompensa; normalização de escala só no treino. Seleção por validação, nunca pelo teste.

A imitação começou com retorno médio de validação -102,1. O melhor PPO posterior chegou a -98,1 na validação e foi salvo após atualizações PPO. Não é uma cópia do checkpoint inicial de imitação.

## Teste separado (100 seeds 20000–20099)
Aleatório: 0/100, -200.
DQN: 100/100, -102,36, desvio-padrão 5,6578.
PPO do zero (checkpoint selecionado): 0/100, -200.
Imitação + PPO: 100/100, -98,13, desvio-padrão 7,8053.
Diferença média pareada (imitação + PPO menos DQN): +4,23 pontos de retorno; neste teste ambos chegam, então são 4,23 ações a menos em média.
Não é evidência de superioridade universal nem comparação independente entre algoritmos. O treino funcional recebe conhecimento do DQN. Houve escolhas exploratórias por validação, sem busca exaustiva nem múltiplas seeds de treino.

Vídeo: três execuções reais, seeds 30000–30002, 104 passos em cada uma, todos com sucesso. Sem aprendizado na demonstração. Tempo do ajuste PPO principal (exclui geração de demonstrações e imitação): 59.6 segundos neste ambiente; o tempo no Windows pode ser diferente.

## Verificação
Auditoria adicional do último checkpoint do controle PPO do zero, depois de 1.000.192 interações: também 0/100 sucessos e retorno médio -200. Os dados estão em resultados/avaliacao_ppo_zero_ultimo.csv e resultados/auditoria_ppo_zero_ultimo.json. Assim, o resultado desfavorável não depende apenas do desempate que selecionou o checkpoint inicial.

Testes de causalidade/reset do histórico, forma e gradientes Conv1D, sinais do clipping, GAE terminal versus timeout. Teste comparativo confirma mesmas posições iniciais nos quatro agentes. Hashes relacionam pesos aos resultados. Curvas vêm dos CSVs; nenhuma curva foi inventada. PDF e vídeo inspecionados visualmente. Não foi validada uma janela gráfica no Windows nesta sessão.

## Fontes
Aula 7 enviada como aula07(2).pdf (versão com PPO, GAE e imitação); aula 6 como apoio. Material do professor não é redistribuído no ZIP.
https://arxiv.org/abs/1707.06347
https://stable-baselines3.readthedocs.io/en/v2.7.1/modules/ppo.html
https://stable-baselines3.readthedocs.io/en/v2.7.1/guide/custom_policy.html
https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml
