## Desafio 3: PPO, Conv1D e comparação com DQN

Experimentos no MountainCar-v0 com PPO-Clip, GAE e extração de features por convolução temporal. Inclui o controle PPO do zero e uma segunda experiência com inicialização por imitação do DQN, seguida de treinamento PPO. A segunda depende das demonstrações do DQN; não é uma comparação independente entre algoritmos.

- [Código e descrição do desafio 3](desafio3/README.md)
- [Guia completo para executar no Windows e VSCode](desafio3/GUIA_COMPLETO.md)
- [Apresentação em PDF](desafio3/resultados/Apresentacao_Desafio3.pdf)
- [Falas dos slides](desafio3/resultados/FALAS_DOS_SLIDES.md)
- [Vídeo da execução](desafio3/resultados/demonstracao_ppo.mp4)
- [Resultados por episódio](desafio3/resultados/avaliacao.csv)
- [Origem dos treinamentos e limitações](desafio3/PROVENIENCIA.md)

No teste com 100 condições iniciais compartilhadas: DQN 100% de sucesso e retorno médio -102,36; PPO do zero 0% e -200; imitação + PPO 100% e -98,13. São resultados de modelos específicos, sem garantia de superioridade geral. A convolução é 1D sobre posição e velocidade, não sobre imagens.
