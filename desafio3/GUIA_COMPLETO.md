# Desafio 3 — Guia completo para Gustavo

## 1. O que foi construído

Dois experimentos: PPO do zero e PPO inicializado por imitação do DQN. A tentativa do zero com um milhão de interações não chegou à meta na validação; ela está preservada, sem omitir a falha. O modelo de demonstração usa primeiro 100 episódios gerados pelo DQN como exemplos, aprende por classificação supervisionada a reproduzir as ações e depois treina por 250 mil interações com PPO. A clonagem de comportamento está na parte de imitação da versão estendida da Aula 7 enviada. Essa dependência precisa ser dita ao professor. O modelo não é PPO independente do DQN.

O algoritmo é um agente PPO-Clip com GAE e extração de features por convolução 1D temporal. O código usa Stable-Baselines3 2.7.1 para o algoritmo PPO, com um extrator e ambiente próprios em PyTorch/Gymnasium. Não afirmamos que o PPO da biblioteca foi implementado do zero. O DQN original do desafio 2 é preservado.

Convolução não é sinônimo de imagem. Aqui a convolução percorre uma sequência de oito observações. Cada observação contém posição e velocidade. A entrada tem dois canais e oito instantes. O filtro de tamanho três examina três instantes vizinhos. Os mesmos pesos se aplicam ao longo da sequência e são aprendidos por backpropagation. A primeira camada produz 16 canais, a segunda 32, e uma camada densa converte o resultado em 64 features. Isso é Conv1D, não CNN 2D sobre pixels. Se o professor exigir explicitamente imagens, esta representação precisa mudar; não apresente a Conv1D como processamento de imagens.

A janela só contém presente e passado. Ao resetar, repetimos o primeiro estado oito vezes. O estado atual já é markoviano para a dinâmica física; o histórico não acrescenta uma variável física indispensável. Ele é uma escolha de representação para experimentar convoluções. Portanto, o estudo não prova que histórico ou CNN são melhores que uma MLP.

## 2. Preparação no Windows e VS Code

Baixe o ZIP e extraia com o Explorador do Windows. Abra no VS Code a pasta IA_Projeto-MountainCar, onde aparecem desafio2 e desafio3. Clique Terminal > Novo Terminal. Não execute os scripts pelo Code Runner, pois ele pode usar outro Python.

Digite cada comando separadamente. Não copie `PS C:\...`, `>` ou `>>`. Se aparecer `>>`, pressione Ctrl+C e cole somente o comando. Não é necessário ativar o ambiente virtual. A pasta `.venv` deste desafio ficará DENTRO de desafio3; ela é independente do ambiente antigo.

```powershell
cd desafio3
py -0p
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verificar.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Se `cd desafio3` falhar, use Arquivo > Abrir Pasta e selecione a própria pasta desafio3. Abra outro terminal e comece em `py -0p`. Se `py` não existir, confira sua instalação Python 3.12 e o launcher. No VS Code: Ctrl+Shift+P > Python: Select Interpreter > escolha desafio3\.venv\Scripts\python.exe. O indicador de versão deve apontar para 3.12. Não misture o Python 3.15 com este ambiente.

## 3. Mostrar o modelo já treinado

O pacote inclui um treinamento real executado no ambiente de assistência, identificado em PROVENIENCIA.md. Você pode demonstrá-lo imediatamente. Não diga que esse treino foi executado no seu notebook se ainda não o executou nele.

```powershell
.\.venv\Scripts\python.exe demonstrar_ppo.py --modelo runs/referencia_ppo/melhor_modelo.zip --episodios 3
```

A janela mostra o carro controlado pelo PPO, sem aprender. Cada episódio é uma tentativa completa. O episódio termina com a chegada à bandeira ou no limite de 200 passos. O retorno é -1 multiplicado pelo número de passos. Seed 30000 inicializa a primeira demonstração, 30001 a segunda, 30002 a terceira; esses números não são limites de sorteio.

## 4. Executar seu próprio treino

```powershell
.\.venv\Scripts\python.exe treinar_ppo.py --saida runs/meu_ppo --passos 250000 --seed 42 --imitar-dqn ../desafio2/runs/meu_treino/melhor_modelo.pt
```

Espere a mensagem Concluido. O tempo depende do computador. O programa usa CPU e uma thread do PyTorch, adequado a redes pequenas. Há 16 ambientes lógicos no mesmo processo. Dezesseis ambientes vezes 16 passos geram 256 transições por lote de coleta. Por isso o total real é arredondado para completar o lote: solicitar 250 mil produz 250.112 passos; solicitar um milhão produz 1.000.192 passos. Isso fica registrado em execucao.json.

A validação acontece perto de cada 10 mil interações, após concluir uma atualização. Ela usa dez episódios fixos com seeds 10000 a 10009. Não aprende durante a validação. O melhor modelo é o que tem maior retorno médio de validação. Ele pode aparecer antes do final. O programa também salva ultimo_modelo.zip. Use melhor_modelo.zip na apresentação.

Se Ctrl+C interromper, o estado disponível é salvo como último modelo; o melhor já validado é preservado. Não existe comando de retomada exata neste pacote. Para outro treino, use outra pasta, por exemplo runs/meu_ppo_seed43. Não apague resultados para repetir o nome. Executar o mesmo comando/seed em outro sistema pode gerar diferenças numéricas.

## 5. Comparar com o seu DQN

```powershell
.\.venv\Scripts\python.exe comparar.py --ppo runs/meu_ppo --dqn ../desafio2/runs/meu_treino --saida resultados_meu_ppo --episodios 100
.\.venv\Scripts\python.exe graficos.py --ppo runs/meu_ppo --dqn ../desafio2/runs/meu_treino --resultados resultados_meu_ppo
```

O programa carrega o DQN do desafio 2 e o PPO selecionado pela validação. Usa seeds 20000 a 20099, separadas da validação, e as mesmas posições iniciais para os quatro agentes. O aleatório escolhe uniformemente uma das três ações. DQN escolhe maior Q; PPO escolhe a ação mais provável. Nenhum deles aprende no teste.

Saídas: avaliacao.csv (cada episódio), resumo.json (estatísticas e hashes dos modelos), graficos/ (PNG), Apresentacao_Desafio3.pdf (sete slides brancos), FALAS_DOS_SLIDES.md (falas atualizadas com os números reais) e slides_conteudo.json. Não substitua manualmente números nos gráficos: execute os comandos novamente após outro treino.

Para refazer somente a avaliação do modelo fornecido:

```powershell
.\.venv\Scripts\python.exe comparar.py --ppo runs/referencia_ppo --saida resultados
.\.venv\Scripts\python.exe graficos.py --ppo runs/referencia_ppo --resultados resultados
```

## 6. Abrir os slides e gravar o vídeo

Há também uma versão editável dos sete slides em https://chatgpt.com/space/page_662f04d584408191b105cb3b180128e0. Você pode exportá-la como PowerPoint pela interface. Para o GitHub, o PDF já está pronto. Se repetir o treino, gere os gráficos e o PDF novamente com graficos.py; a versão editável não se atualiza sozinha.

```powershell
Start-Process .\resultados\Apresentacao_Desafio3.pdf
Start-Process .\resultados\demonstracao_ppo.mp4
.\.venv\Scripts\python.exe demonstrar_ppo.py --modelo runs/meu_ppo/melhor_modelo.zip --episodios 3
.\.venv\Scripts\python.exe demonstrar_ppo.py --modelo runs/meu_ppo/melhor_modelo.zip --episodios 3 --video resultados_meu_ppo/demonstracao_ppo.mp4
```

O modo --video grava as imagens reais do simulador, sem abrir a janela. Acompanhe a confirmação de cada tentativa no terminal. Espere terminar antes de abrir o MP4. Ele usa FFmpeg fornecido pelo pacote imageio-ffmpeg. Nenhum resultado é animado ou simulado para parecer sucesso.

## 7. Mostrar o DQN antigo usando o novo Python

Permaneça na pasta desafio3:

```powershell
.\.venv\Scripts\python.exe ..\desafio2\demonstrar.py --modo aleatorio --episodios 1
.\.venv\Scripts\python.exe ..\desafio2\demonstrar.py --modelo ../desafio2/runs/meu_treino/melhor_modelo.pt --episodios 3
```

Apresente os slides primeiro. Depois mostre uma tentativa aleatória, o DQN e três tentativas do PPO. Se o tempo for curto, mostre só PPO e o gráfico da comparação. Tenha o vídeo aberto como alternativa. Não treine ao vivo: carregue os pesos.

## 8. PPO explicado do zero

Política é a regra de escolha de ações. No PPO, uma rede chamada ator transforma as features em três probabilidades que somam um. Por exemplo, esquerda 0,7, neutro 0,1, direita 0,2. No treino a ação é sorteada segundo essas probabilidades. Na avaliação usamos a maior probabilidade. O crítico é outro ramo da rede, que estima o retorno futuro do estado, V(s). Ele ajuda a julgar se o resultado foi melhor ou pior que o esperado. O extrator Conv1D é compartilhado entre ator e crítico; ambos contribuem para aprender seus filtros.

Vantagem não é recompensa imediata. Uma ação pode receber -1 e ter vantagem positiva se a trajetória for melhor que a expectativa do crítico. Isso faz sentido no MountainCar, onde todas as recompensas imediatas são negativas.

O PPO coleta um lote com a política atual e guarda a probabilidade antiga das ações (como logaritmo). Depois atualiza a política várias vezes usando esse lote. A razão de probabilidades é r = exp(logp_nova - logp_antiga). Se a ação ficou mais provável, a razão é maior que um. Se ficou menos provável, é menor.

Objetivo recortado: média de min(r*A, clip(r, 1-epsilon, 1+epsilon)*A). Epsilon=0,2 dá limites 0,8 e 1,2 na parte recortada. A ação com vantagem positiva recebe incentivo para aumentar a probabilidade até saturar; a ação com vantagem negativa recebe incentivo para reduzir. O clipping não obriga toda probabilidade a ficar dentro dos limites e não garante melhoria monotônica. Há ainda parada antecipada por KL aproximada acima de 1,5 vezes target_kl. Não confunda epsilon de clipping com epsilon-greedy do DQN.

O crítico aprende a aproximar retornos calculados com as vantagens. O otimizador Adam ajusta os pesos para reduzir a combinação de perda do ator e do crítico, com termo de entropia que pode incentivar exploração. O histórico não é um replay de transições antigas: o lote do PPO é recente, usado por poucas épocas e substituído.

## 9. GAE, gamma e lambda

Erro TD: delta_t = recompensa_t + gamma * V(proximo_estado) - V(estado_atual). GAE combina os erros seguintes: A_t = delta_t + gamma*lambda*delta_(t+1) + (gamma*lambda)^2*delta_(t+2) + ... . Na implementação, calculamos de trás para frente.

Gamma=0,99 desconta recompensas futuras e define o objetivo. Lambda=0,98 controla como estimamos a vantagem, equilibrando dependência do crítico e soma de resultados observados. São conceitos distintos. Quanto mais próximo de zero o lambda, mais a estimativa se apoia no erro de um passo; próximo de um usa uma sequência mais longa. Isso costuma trocar viés por variância; não é uma garantia universal.

Ao alcançar a meta, o valor futuro é zero. Ao atingir o limite externo de 200 passos, usamos estimativa do estado final para o aprendizado, mas não propagamos vantagens para o episódio seguinte. O SB3 trata essa distinção. Nos gráficos, a soma do episódio continua sendo bruta, sem gamma e sem normalização.

## 10. Normalização e comparação justa

Posição e velocidade têm escalas distintas; ambas são colocadas em [-1,1] pelos limites físicos. Essa transformação é fixa e não usa dados futuros nem estatísticas de teste.

No PPO, VecNormalize também ajusta a escala de recompensa durante o treino com estatísticas correntes dos retornos descontados. Ele não adiciona bônus de altura ou velocidade. O Monitor registra a recompensa original antes da normalização. No teste e na demonstração não precisamos carregar estatísticas de observação porque norm_obs=False; a normalização física está dentro do wrapper. Os arquivos normalizacao*.pkl preservam as estatísticas de treino, mas não são necessários para escolher ações.

Comparar com o DQN exige reconhecer as diferenças: CNN/histórico versus MLP/estado atual, recompensa normalizada versus bruta no treino, e demonstrações adicionais para a versão inicializada por imitação; o PPO do zero usa mais interações. O gráfico até 250 mil permite examinar uma faixa de orçamento comum, mas não isola o efeito do algoritmo. Para isso, precisaríamos controlar arquiteturas, orçamento e pré-processamento e repetir várias seeds. Não diga que o teste prova que um método é universalmente superior.

## 11. Como ler os gráficos

Aprendizado: eixo x = interações com o ambiente; eixo y = retorno médio em dez episódios de validação. -100 é melhor que -200. Uma curva plana em -200 indica que a política avaliada continua atingindo o limite, não que o script parou. O aprendizado pode piorar temporariamente.

Comparação: taxa de sucesso é fração das tentativas que chegam à bandeira. Retorno médio é média da soma de -1 por episódio. Quando um agente falha, a duração 200 não significa 200 passos até a meta. Consulte mean_steps_success, que pode ser nulo se não houve sucesso.

Variação: as curvas mostram o retorno de cada modelo em cada tentativa pareada. Oscilações maiores indicam maior sensibilidade às condições iniciais nessas tentativas. O gráfico pareado mostra retorno PPO menos retorno DQN, tentativa por tentativa. Valor positivo favorece PPO. O intervalo bootstrap em resumo.json reamostra episódios pareados e só descreve estes modelos fixos. Não representa variação entre treinos.

Treino: pontos com exploração e média móvel de 50 episódios. Não confunda essa curva com a validação determinística. Diagnósticos adicionais: entropia mede dispersão das probabilidades; KL aproximada indica mudança da política. Loss menor não garante maior sucesso.

## 12. GitHub, passo a passo

A pasta desafio2 original é preservada. Este pacote contém uma cópia do repositório e a nova pasta desafio3. Não envie o ZIP como substituto do código.

Pelo navegador: abra seu repositório, clique Add file > Upload files. Arraste somente a pasta desafio3 limpa, sem .venv nem __pycache__. Confira os caminhos desafio3/ambiente.py e desafio3/README.md. Faça o commit com a mensagem "Adiciona PPO com Conv1D e comparação com DQN". O upload pelo navegador não aplica o .gitignore aos arquivos arrastados. Se houver muitos arquivos, envie em grupos mantendo os caminhos. O PDF da apresentação fica em desafio3/resultados/Apresentacao_Desafio3.pdf.

Se você já usa Git instalado, copie desafio3 para seu clone existente (aquele que tem a pasta .git). No terminal da RAIZ do clone:

```powershell
git status
git add desafio3
git diff --cached --stat
git commit -m "Adiciona PPO com Conv1D e comparacao com DQN"
git push origin main
```

Antes do commit, confirme que não aparece .venv ou __pycache__ na lista. O .gitignore dentro de desafio3 protege o envio via Git. Se houver erro de push por alterações remotas, não use force: atualize o clone e resolva o conflito. O pacote de download não inclui credenciais nem a pasta .git.

No README da raiz, acrescente links para desafio3/README.md, o PDF, o vídeo e os CSVs. Não apague os desafios anteriores. Os modelos .zip do PPO são arquivos de pesos do SB3, não o ZIP de distribuição do projeto; esses modelos devem ir para o GitHub com os resultados correspondentes.

O texto exato para acrescentar ao README da raiz está em README_RAIZ_TRECHO.md. Abra o README na página inicial do repositório, clique no lápis, cole esse trecho no final e confirme o commit.

## 13. Perguntas rápidas do professor

Por que convolução? Para aprender features do movimento usando filtros compartilhados ao longo de uma janela temporal. Não afirmamos que era necessária nem superior.

Você usou imagens? Não. Convolução 1D em posição e velocidade ao longo do tempo.

O que é uma feature? Uma característica numérica usada pela rede. Aqui as 64 features são combinações aprendidas do histórico, não rótulos manuais como "subindo".

PPO tem rede-alvo? Não a rede-alvo periódica do DQN. Ele guarda probabilidades da política que coletou o lote para calcular a razão durante as atualizações.

Quem escolhe a ação? O ator. O crítico auxilia o treinamento. Na avaliação usamos a ação de maior probabilidade.

Você programou PPO do zero? Não. Integrei a implementação de referência do Stable-Baselines3 com um extrator Conv1D próprio, protocolo de avaliação e geração dos resultados. As fórmulas didáticas estão em estudar_ppo.py.

Por que mais passos? A eficiência de dados difere entre algoritmos e configurações. O orçamento maior foi registrado, sem afirmar igualdade de recursos.

Cem episódios são cem treinos? Não. São cem testes do mesmo modelo, sem ajustar pesos.

Como repetir? Código, versões, seeds, pesos, CSVs e hashes estão no pacote. Um novo treino pode variar conforme plataforma e versão. Use uma pasta nova e gere resultados novamente.


## 14. PPO do zero e inicialização por imitação

Para repetir o controle do zero, sem professor DQN:

```powershell
.\.venv\Scripts\python.exe treinar_ppo.py --saida runs/novo_ppo_do_zero --passos 1000000 --seed 42 --entropia 0.01
```

Não foi ocultado um resultado desfavorável: as duas tentativas preliminares do zero estão no pacote, uma sem bônus de entropia e outra com 0,01. A segunda é o controle mostrado. Ambas foram avaliadas na validação; o teste final não foi usado para ajustar hiperparâmetros. Quando nenhuma validação supera -200, o critério de seleção mantém o checkpoint inicial, porque as pontuações empatam. Isso é informado em melhor.json. O último modelo treinado também foi preservado.

Na versão funcional, imitar.py gera 100 trajetórias com o DQN em seeds 40000–40099, registra quantas interações foram usadas e treina o ator com entropia cruzada por 30 épocas. Em seguida, treinar_ppo.py executa PPO de verdade, com recompensas e GAE. Os dados do professor não ficam sendo consultados durante a execução do agente final. As features convolucionais participam tanto da imitação quanto do ajuste por PPO.

A acurácia registrada em imitacao.csv é a fração de ações imitadas corretamente no conjunto de treinamento; não é taxa de sucesso no ambiente. O ponto zero da curva PPO mostra a política após a imitação, não uma inicialização aleatória. O modelo salvo como melhor só pode ser escolhido depois de atualizações PPO, nunca no ponto zero. O pacote preserva inicial_imitacao.zip para auditoria.

Fala obrigatória: "O PPO do zero não resolveu a tarefa nesta configuração. Para uma segunda experiência, usei demonstrações do DQN para inicializar o ator e depois fiz o ajuste com PPO. Portanto, a versão funcional aproveita conhecimento do DQN e não representa uma comparação independente entre algoritmos."

Se o professor exigir exclusivamente PPO do zero, apresente o controle e suas limitações, sem chamar o agente inicializado por imitação de solução do zero. Não substitua a descrição por 'PPO puro'.
