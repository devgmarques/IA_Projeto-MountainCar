# IA — MountainCar

Projeto da disciplina de Inteligência Artificial da Universidade Federal de Uberlândia (UFU).

**Aluno:** Gustavo Marques Oliveira  
**Ambiente:** MountainCar-v0, da biblioteca Gymnasium  
**Métodos estudados:** DQN e PPO

## 1. Descrição do problema

Controlar um carro com motor limitado para alcançar a bandeira na encosta direita de um vale.

O motor não é suficiente para subir diretamente. O agente precisa coordenar os impulsos para ganhar embalo e alcançar a meta, reduzindo o número de passos.

O projeto utiliza a simulação existente do Gymnasium e desenvolve os agentes, o treinamento, a avaliação e a análise dos resultados.

## 2. Ambiente e estado observado

O vale e os parâmetros físicos são fixos. O carro começa com velocidade zero e uma posição sorteada próxima ao fundo do vale.

O estado observado contém dois números:

- **Posição:** localização horizontal do carro.
- **Velocidade:** rapidez e sentido do movimento.

Com a física fixa, posição, velocidade e ação determinam a evolução do carro. A posição sozinha não basta: dois carros no mesmo lugar podem estar se movendo em sentidos diferentes.

A imagem do ambiente é usada para visualização. Os agentes deste projeto não recebem imagens como entrada.

## 3. Ações

| Código | Ação |
|---|---|
| 0 | Aplicar força do motor para a esquerda |
| 1 | Não aplicar força do motor |
| 2 | Aplicar força do motor para a direita |

O agente escolhe uma ação por passo. Não aplicar força não faz o carro parar: a velocidade atual e a gravidade continuam atuando.

## 4. Recompensa e encerramento

A recompensa original é **−1 por passo**, inclusive no passo que alcança a meta. Não há bônus positivo de chegada.

Sem desconto, o retorno de uma tentativa com T passos é **G = −T**. Portanto, alcançar a meta em 120 passos produz retorno −120, melhor que −180 em 180 passos.

Uma tentativa termina por:

- **Sucesso:** posição maior ou igual a 0,5 e velocidade maior ou igual a zero, na configuração padrão.
- **Truncamento:** limite externo de 200 passos.

Truncamento não significa sucesso. Se o tempo restante fosse parte explícita de um problema de horizonte finito, ele também precisaria integrar o estado.

## 5. Desafio 2 — DQN

O DQN aprende a estimar o retorno futuro de cada ação, representado por Q(s, a).

### Rede e treinamento

- Entrada: posição e velocidade.
- Duas camadas ocultas de 64 neurônios, com ReLU.
- Saída: três valores Q, um para cada ação.
- Memória de experiências e rede-alvo.
- Exploração durante o treinamento por epsilon-greedy.
- 250.000 interações de treinamento.
- Seed de treinamento: 42.

O treinamento foi realizado localmente. O modelo foi selecionado pela validação e avaliado em 100 episódios, sem atualização dos pesos durante o teste.

### Resultados

| Agente | Sucessos | Retorno médio |
|---|---:|---:|
| Aleatório | 0/100 | −200,00 |
| DQN | 100/100 | −102,36 |

Como o DQN teve sucesso em todas essas tentativas, sua duração média até a meta foi de 102,36 passos.

Esses resultados correspondem a um único treinamento.

### Arquivos

- [Apresentação do Desafio 2](desafio2/runs/meu_treino/slides_resultados.pdf)
- [Código do treinamento](desafio2/treinar.py)
- [Modelo treinado](desafio2/runs/meu_treino/melhor_modelo.pt)
- [Dados e gráficos](desafio2/runs/meu_treino)
- [Vídeo da demonstração](desafio2/runs/meu_treino/demonstracao.mp4)
- [Guia de execução](desafio2/GUIA_COMPLETO.md)

## 6. Desafio 3 — PPO e extração de características

O Desafio 3 utiliza PPO-Clip com GAE, por meio da biblioteca Stable-Baselines3, com um extrator de características implementado em PyTorch.

O PPO utiliza:

- **Ator:** calcula as probabilidades das ações.
- **Crítico:** estima o retorno futuro do estado.
- **GAE:** estima as vantagens das ações a partir das experiências.
- **Clipping:** reduz o incentivo a mudanças excessivas na política durante as atualizações.

### Representação com Conv1D

A entrada contém as oito observações mais recentes de posição e velocidade.

Duas camadas convolucionais 1D e uma camada densa transformam esse histórico em 64 características numéricas, utilizadas pelo ator e pelo crítico.

A convolução percorre o tempo, não imagens. O histórico contém apenas informações presentes e passadas.

Posição e velocidade atuais já descrevem o estado físico necessário. O histórico foi utilizado para experimentar uma representação temporal; o projeto não demonstra que essa representação seja superior à entrada simples.

### Experimento A — PPO do zero

O agente começa sem exemplos do DQN e aprende pelas próprias interações com o ambiente.

O controle principal foi treinado com:

- Seed 42.
- 1.000.192 interações efetivas.
- Convolução temporal.
- Coeficiente de entropia 0,01.

Nas avaliações realizadas, não alcançou a meta.

As validações empataram em −200, fazendo o critério de seleção manter o checkpoint inicial. O último checkpoint, após o treinamento completo, também foi avaliado separadamente e obteve 0/100 sucessos.

### Experimento B — Imitação seguida de PPO

Como experiência adicional:

1. O DQN treinado gera 100 trajetórias de demonstração.
2. O ator aprende inicialmente a reproduzir as ações dessas demonstrações.
3. O agente realiza mais 250.112 interações de treinamento com PPO.

As demonstrações envolveram 10.253 interações adicionais.

**Essa versão utiliza conhecimento do DQN. Portanto, não representa PPO treinado independentemente do zero.**

Durante a execução do agente final, o DQN não é consultado.

## 7. Comparação dos resultados

A avaliação utiliza as mesmas 100 seeds de teste para os agentes, de 20000 a 20099, sem atualizar os pesos.

DQN e PPO usam escolhas determinísticas na avaliação. O agente aleatório sorteia uma das três ações.

| Agente | Sucessos | Retorno médio |
|---|---:|---:|
| Aleatório | 0/100 | −200,00 |
| DQN | 100/100 | −102,36 |
| PPO do zero | 0/100 | −200,00 |
| Imitação + PPO | 100/100 | −98,13 |

Os resultados de PPO apresentados são os treinamentos de referência fornecidos no pacote, executados no ambiente de assistência. O código permite repetir o treinamento e a avaliação localmente.

### Conclusão

Nas configurações avaliadas, o DQN apresentou melhor desempenho que o PPO treinado do zero.

A versão com imitação seguida de PPO alcançou a meta em todas as tentativas e utilizou, em média, 4,23 passos a menos que o DQN nesse teste. Entretanto, ela recebeu demonstrações do DQN, e seu resultado não pode ser atribuído exclusivamente ao PPO.

Não foi determinada a causa do insucesso do PPO do zero. Exploração, arquitetura e parâmetros são possibilidades a investigar, não causas comprovadas.

### Limitações

- Uma seed de treinamento por configuração.
- Arquiteturas e representações de entrada diferentes.
- Orçamentos de treinamento diferentes.
- Normalização de recompensa no treinamento PPO; a avaliação utiliza a recompensa original.
- Demonstrações adicionais na experiência com imitação.
- Cem testes de um modelo não equivalem a cem treinamentos independentes.

Os resultados não permitem concluir que um algoritmo seja universalmente superior ao outro.

## 8. Arquivos do Desafio 3

- [Descrição e código](desafio3/README.md)
- [Treinamento PPO](desafio3/treinar_ppo.py)
- [Ambiente e extrator Conv1D](desafio3/ambiente.py)
- [Inicialização por imitação](desafio3/imitar.py)
- [Comparação dos agentes](desafio3/comparar.py)
- [Geração dos gráficos](desafio3/graficos.py)
- [Demonstração do agente](desafio3/demonstrar_ppo.py)
- [Guia completo de execução](desafio3/GUIA_COMPLETO.md)
- [Apresentação](desafio3/resultados/Apresentacao_Desafio3.pdf)
- [Falas dos slides](desafio3/resultados/FALAS_DOS_SLIDES.md)
- [Resultados por episódio](desafio3/resultados/avaliacao.csv)
- [Gráficos](desafio3/resultados/graficos)
- [Vídeo de imitação + PPO](desafio3/resultados/demonstracao_ppo.mp4)
- [Origem dos resultados e verificações](desafio3/PROVENIENCIA.md)

## 9. Como executar

Utilize Python 3.12 e siga o guia do desafio correspondente.

O guia do Desafio 3 apresenta os comandos para:

1. Criar o ambiente virtual e instalar as dependências.
2. Verificar a instalação.
3. Demonstrar os modelos fornecidos.
4. Executar novos treinamentos.
5. Avaliar os agentes.
6. Gerar gráficos e apresentação.
7. Gravar um vídeo da execução.

Ao repetir um treinamento, utilize uma pasta de saída nova e gere novamente os resultados antes de atualizar os números apresentados neste README.

## 10. Referências

- [MountainCar — documentação do Gymnasium](https://gymnasium.farama.org/environments/classic_control/mountain_car/)
- [Código oficial do ambiente](https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/classic_control/mountain_car.py)
- [PPO — Stable-Baselines3 2.7.1](https://stable-baselines3.readthedocs.io/en/v2.7.1/modules/ppo.html)
- [Artigo Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- Aulas 6 e 7 da disciplina, utilizadas como material de apoio.
