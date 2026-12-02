## Slide 1 — MountainCar com features temporais

O objetivo continua sendo levar o carro até a bandeira. O carro precisa ganhar embalo. O experimento inclui PPO do zero e PPO inicializado por imitação do DQN. Para usar convoluções sem processar imagens, organizei os oito estados mais recentes como uma sequência. Cada estado contém posição e velocidade. Uma convolução 1D aplica filtros aprendidos a pequenos trechos dessa sequência. Ela produz características, chamadas features, que ajudam a rede a representar o movimento. A sequência inclui o estado atual e só usa o passado. No reinício, repetimos o estado inicial para não misturar tentativas. Como posição e velocidade já descrevem a dinâmica, o histórico é redundante, mas permite estudar uma representação temporal.

## Slide 2 — PPO-Clip e GAE

PPO significa Proximal Policy Optimization. O ator atribui probabilidades às ações e o crítico estima o retorno do estado. Durante o treino, sorteamos ações segundo a política. O GAE combina erros do crítico para estimar a vantagem, isto é, se uma ação foi melhor ou pior que o esperado. Não exige recompensa positiva: receber menos penalidades que o esperado já pode gerar vantagem positiva. O PPO compara a probabilidade nova de uma ação com a antiga. O clipping retira o incentivo de mudar demais essa probabilidade na direção favorável. Não trava diretamente os pesos nem garante melhora a cada atualização. Reutilizamos apenas o lote recente por quatro épocas, depois coletamos novos dados. Na demonstração escolhemos a ação mais provável.

## Slide 3 — DQN e PPO: diferenças do experimento

O DQN aprende valores Q para as ações, usa memória de experiências e uma rede-alvo. O PPO aprende diretamente uma política e usa um crítico e GAE. Usei o DQN já treinado no desafio 2 e executei um novo treino de PPO. O orçamento do controle PPO do zero é maior, a arquitetura também muda e sua recompensa é normalizada durante o treino. Portanto, esta é uma comparação entre as configurações implementadas, não uma prova de que um algoritmo é superior em geral. Os modelos são selecionados por validação e só depois avaliados nas mesmas seeds de teste. O PPO principal recebe exemplos do DQN antes das atualizações PPO. Ele não é independente do professor DQN. Também mostro o PPO do zero como controle. O treino PPO fornecido no pacote foi executado no ambiente de assistência; o guia permite reproduzi-lo no meu computador.

## Slide 4 — Curvas de aprendizado

O eixo horizontal conta interações de treino, não episódios nem épocas. O vertical mostra a média do retorno original em dez tentativas de validação. Menos negativo significa melhor. O gráfico da esquerda limita os experimentos aos primeiros 250 mil passos. O da direita mostra todo o orçamento, sem prolongar artificialmente a curva do DQN. A curva da imitação seguida de PPO começa depois da fase de imitação. As interações adicionais do professor estão registradas em imitacao.json. Oscilações são resultados reais. No PPO, a avaliação acontece no fim de uma atualização, perto de cada dez mil passos. O melhor modelo PPO foi selecionado no passo 250112, pelo retorno de validação -98.10.

## Slide 5 — Resultados no teste separado

No teste, o PPO do zero obteve 0% de sucesso. O agente aleatório obteve 0% de sucesso. O DQN obteve 100% e retorno médio -102.36. O PPO inicializado por imitação obteve 100% e retorno médio -98.13. Cada agente teve 100 tentativas com as mesmas posições iniciais. A recompensa continua menos um por ação, então o retorno mede o negativo da duração. Quando há falhas, a média de duração não pode ser chamada de tempo médio para chegar à meta. Cem por cento nestas tentativas não garante sucesso em qualquer situação.

## Slide 6 — Variação e limites da comparação

O gráfico da esquerda mostra o retorno de cada modelo nas mesmas tentativas. As oscilações mostram como as posições iniciais influenciam o resultado. No gráfico da direita subtraí o retorno do DQN do retorno do PPO em cada condição inicial: acima de zero favorece PPO e abaixo favorece DQN. A diferença média foi 4.23. Os testes medem variação entre episódios de modelos fixos. Para medir variação do treinamento precisaríamos repetir ambos os métodos com várias seeds de treino. O modelo demonstrado recebeu exemplos do DQN. Sua eficiência não pode ser atribuída apenas ao PPO. Não concluímos que PPO é sempre melhor ou pior.

## Slide 7 — Resultados durante o treinamento

Estes gráficos mostram as tentativas durante o aprendizado, quando ainda existe exploração. Os pontos são episódios e a linha suaviza a média de cinquenta episódios. A curva pode ser diferente da validação porque a validação não sorteia ações para explorar. Agora vou carregar os pesos salvos do PPO e mostrar três tentativas. Não há aprendizado nessa demonstração. O vídeo também foi gravado de uma execução real e serve como alternativa se a janela não abrir.