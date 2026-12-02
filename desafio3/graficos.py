"""Gera gráficos e apresentação branca exclusivamente a partir dos CSVs reais."""
import argparse,csv,json,hashlib,textwrap
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

COLORS={'dqn':'#2563eb','ppo':'#e07621','aleatorio':'#94a3b8','ppo_zero':'#7c3aed'}
LABEL={'dqn':'DQN','ppo':'Imitação + PPO','aleatorio':'Aleatório','ppo_zero':'PPO do zero'}
def ler(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def floats(rows,key):return np.array([float(r[key]) for r in rows])
def estilo(ax):
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
def salvar(fig,path):
    fig.tight_layout();fig.savefig(path,dpi=170,bbox_inches='tight');plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ppo',default='runs/referencia_ppo');p.add_argument('--dqn',default='../desafio2/runs/meu_treino')
    p.add_argument('--ppo-zero',default='runs/ppo_do_zero');p.add_argument('--resultados',default='resultados');a=p.parse_args()
    out=Path(a.resultados);g=out/'graficos';g.mkdir(parents=True,exist_ok=True)
    resumo=json.loads((out/'resumo.json').read_text(encoding='utf-8'))
    if not (Path(a.ppo)/'imitacao.json').is_file():
        p.error('--ppo deve apontar para o experimento com imitação; indique o controle do zero em --ppo-zero.')
    for name,base,filename in [('ppo',a.ppo,'melhor_modelo.zip'),('dqn',a.dqn,'melhor_modelo.pt'),('ppo_zero',a.ppo_zero,'melhor_modelo.zip')]:
        assert hashlib.sha256((Path(base)/filename).read_bytes()).hexdigest()==resumo['protocol'][name+'_sha256'],'Modelo mudou. Refaça comparar.py.'
    val={n:ler(Path(base)/'validacao.csv') for n,base in [('dqn',a.dqn),('ppo',a.ppo),('ppo_zero',a.ppo_zero)]}
    dados=ler(out/'avaliacao.csv');n=resumo['ppo']['episodes']
    plt.rcParams.update({'font.size':11,'axes.titleweight':'bold','figure.facecolor':'white','axes.facecolor':'white'})
    fig,axs=plt.subplots(1,2,figsize=(12.5,4.5))
    for ax in axs:
        for name,rows in val.items():
            ax.plot(floats(rows,'step')/1000,floats(rows,'mean_return'),label=LABEL[name],color=COLORS[name],lw=1.8)
        ax.set(xlabel='Interações de treino (milhares)',ylabel='Retorno médio na validação',ylim=(-205,-70));estilo(ax);ax.legend()
    axs[0].set(xlim=(0,250),title='Intervalo comum: até 250 mil passos')
    axs[1].set_title('Todo o orçamento de cada método')
    salvar(fig,g/'aprendizado.png')
    fig,axs=plt.subplots(1,2,figsize=(12.5,4.5));names=['aleatorio','dqn','ppo_zero','ppo']
    su=[100*resumo[k]['success_rate'] for k in names];ret=[resumo[k]['mean_return'] for k in names]
    axs[0].bar([LABEL[k] for k in names],su,color=[COLORS[k] for k in names]);axs[0].set(ylim=(0,115),ylabel='Sucesso (%)',title=f'Mesmas {n} seeds por agente')
    axs[1].bar([LABEL[k] for k in names],ret,color=[COLORS[k] for k in names]);axs[1].set(ylim=(-225,0),ylabel='Retorno médio (maior é melhor)',title='Recompensa original, sem desconto')
    for ax,values in zip(axs,[su,ret]):
        estilo(ax)
        for i,v in enumerate(values):ax.text(i,v+(3 if ax==axs[0] else -10),f'{v:.2f}',ha='center')
    salvar(fig,g/'comparacao.png')
    fig,axs=plt.subplots(1,2,figsize=(12.5,4.5))
    ds={k:np.array([float(r['return']) for r in dados if r['agent']==k]) for k in ['dqn','ppo']}
    
    for k in ['dqn','ppo']:axs[0].plot(range(1,n+1),ds[k],label=LABEL[k],color=COLORS[k],lw=1)
    axs[0].legend()
    axs[0].set(title='Variação entre episódios',xlabel='Tentativa pareada',ylabel='Retorno original');estilo(axs[0])
    delta=ds['ppo']-ds['dqn'];axs[1].plot(range(1,n+1),delta,color=COLORS['ppo'],lw=1)
    axs[1].axhline(0,color='black',lw=.8);axs[1].set(xlabel='Tentativa pareada',ylabel='Retorno imitação + PPO − DQN',title='Acima de zero favorece PPO');estilo(axs[1])
    salvar(fig,g/'variacao.png')
    fig,axs=plt.subplots(1,2,figsize=(12.5,4.5))
    for ax,name,base in zip(axs,['dqn','ppo'],[a.dqn,a.ppo]):
        rows=ler(Path(base)/'treino.csv');x=floats(rows,'step')/1000;y=floats(rows,'return')
        ax.scatter(x,y,s=2,alpha=.15,color=COLORS[name]);win=50
        if len(y)>=win:ax.plot(x[win-1:],np.convolve(y,np.ones(win)/win,mode='valid'),color=COLORS[name],label='Média móvel de 50 episódios')
        ax.set(title=LABEL[name]+' durante exploração',xlabel='Interações (milhares)',ylabel='Retorno original');ax.legend();estilo(ax)
    salvar(fig,g/'episodios_treino.png')
    prog=ler(Path(a.ppo)/'progress.csv');fig,axs=plt.subplots(1,2,figsize=(12.5,4))
    for ax,key,title in zip(axs,['train/entropy_loss','train/approx_kl'],['Entropia da política','KL aproximada']):
        valid=[r for r in prog if r.get(key) and r.get('time/total_timesteps')]
        y=floats(valid,key)*(-1 if 'entropy' in key else 1)
        ax.plot(floats(valid,'time/total_timesteps')/1000,y,color=COLORS['ppo']);ax.set(title=title,xlabel='Interações (milhares)');estilo(ax)
    salvar(fig,g/'diagnosticos_ppo.png')
    m=resumo['ppo'];d=resumo['dqn'];meta=json.loads((Path(a.ppo)/'execucao.json').read_text());best=json.loads((Path(a.ppo)/'melhor.json').read_text())
    dp=float(resumo['paired_difference']['mean']);sd=m['std_return']
    specs=[
      dict(title='MountainCar com features temporais',body=['Objetivo: alcançar a bandeira em até 200 ações. Recompensa: −1 por ação.',
           'Entrada PPO: oito estados recentes, cada um com posição e velocidade.',
           'Conv1D: filtros sobre o tempo. Duas camadas convolucionais produzem 64 features.',
           'Essas features alimentam o ator e o crítico. Não usamos imagens nem estados futuros.'],footer='Gustavo Marques Oliveira · IA / UFU · Desafio 3'),
      dict(title='PPO-Clip e GAE',body=['Ator: calcula probabilidades para as três ações. Crítico: estima V(s).',
           'Vantagem: quão favorável foi a ação em relação à expectativa do crítico.',
           'Razão = probabilidade nova / probabilidade da política que coletou o lote.',
           'Clipping (0,2): reduz o incentivo a mudanças excessivas. Não é uma garantia rígida.',
           'GAE combina erros de previsão ao longo da trajetória. Gamma = 0,99 e lambda = 0,98.',
           'Coletar dados recentes, calcular vantagens, atualizar por quatro épocas e coletar de novo.'],footer='Aula 7, slides 11–21. Implementação PPO/GAE: Stable-Baselines3 2.7.1.'),
      dict(title='DQN e PPO: diferenças do experimento',body=['Imitação inicial: o DQN fornece exemplos de ações. Depois, PPO ajusta a política.',
           'DQN: estima Q(s,a), usa replay e rede-alvo. Entrada: estado atual. MLP 2–64–64–3.',
           'PPO: otimiza a política com ator–crítico e GAE. Entrada: histórico com Conv1D.',
           f'DQN: 250.000 passos. Imitação + PPO: {meta["steps_completed"]:,} passos PPO, além das demonstrações.',
           'PPO normaliza a recompensa somente no treino. Avaliação usa o −1 original.',
           f'Seleção pela validação em dez seeds. Teste final pareado: {n} seeds novas.',
           'PPO do zero: controle separado com um milhão de passos. Imitação + PPO depende do DQN.'],footer='DQN original do repositório. PPO de referência executado no ambiente de assistência.'),
      dict(title='Curvas de aprendizado',image='aprendizado.png',body=[],footer='Cada ponto: média de dez episódios sem exploração. Curva maior = retorno melhor. PPO avalia após blocos de 256 passos.'),
      dict(title='Resultados no teste separado',image='comparacao.png',body=[],footer=f'DQN: {d["successes"]}/{n}, retorno {d["mean_return"]:.2f}. Imitação + PPO: {m["successes"]}/{n}, retorno {m["mean_return"]:.2f}. Sem atualização dos pesos.'),
      dict(title='Variação e limites da comparação',image='variacao.png',body=[],footer=f'Diferença média imitação + PPO − DQN: {dp:.2f}. Desvio-padrão PPO: {sd:.2f}. Variação entre episódios não equivale a variação entre treinos.'),
      dict(title='Resultados durante o treinamento',image='episodios_treino.png',body=[],footer='Pontos: episódios com exploração. Linha: média móvel de 50 episódios. Modelo para demonstração escolhido pela validação.')]
    falas=[
      'O objetivo continua sendo levar o carro até a bandeira. O carro precisa ganhar embalo. O experimento inclui PPO do zero e PPO inicializado por imitação do DQN. Para usar convoluções sem processar imagens, organizei os oito estados mais recentes como uma sequência. Cada estado contém posição e velocidade. Uma convolução 1D aplica filtros aprendidos a pequenos trechos dessa sequência. Ela produz características, chamadas features, que ajudam a rede a representar o movimento. A sequência inclui o estado atual e só usa o passado. No reinício, repetimos o estado inicial para não misturar tentativas. Como posição e velocidade já descrevem a dinâmica, o histórico é redundante, mas permite estudar uma representação temporal.',
      'PPO significa Proximal Policy Optimization. O ator atribui probabilidades às ações e o crítico estima o retorno do estado. Durante o treino, sorteamos ações segundo a política. O GAE combina erros do crítico para estimar a vantagem, isto é, se uma ação foi melhor ou pior que o esperado. Não exige recompensa positiva: receber menos penalidades que o esperado já pode gerar vantagem positiva. O PPO compara a probabilidade nova de uma ação com a antiga. O clipping retira o incentivo de mudar demais essa probabilidade na direção favorável. Não trava diretamente os pesos nem garante melhora a cada atualização. Reutilizamos apenas o lote recente por quatro épocas, depois coletamos novos dados. Na demonstração escolhemos a ação mais provável.',
      'O DQN aprende valores Q para as ações, usa memória de experiências e uma rede-alvo. O PPO aprende diretamente uma política e usa um crítico e GAE. Usei o DQN já treinado no desafio 2 e executei um novo treino de PPO. O orçamento do controle PPO do zero é maior, a arquitetura também muda e sua recompensa é normalizada durante o treino. Portanto, esta é uma comparação entre as configurações implementadas, não uma prova de que um algoritmo é superior em geral. Os modelos são selecionados por validação e só depois avaliados nas mesmas seeds de teste. O PPO principal recebe exemplos do DQN antes das atualizações PPO. Ele não é independente do professor DQN. Também mostro o PPO do zero como controle. O treino PPO fornecido no pacote foi executado no ambiente de assistência; o guia permite reproduzi-lo no meu computador.',
      f'O eixo horizontal conta interações de treino, não episódios nem épocas. O vertical mostra a média do retorno original em dez tentativas de validação. Menos negativo significa melhor. O gráfico da esquerda limita os experimentos aos primeiros 250 mil passos. O da direita mostra todo o orçamento, sem prolongar artificialmente a curva do DQN. A curva da imitação seguida de PPO começa depois da fase de imitação. As interações adicionais do professor estão registradas em imitacao.json. Oscilações são resultados reais. No PPO, a avaliação acontece no fim de uma atualização, perto de cada dez mil passos. O melhor modelo PPO foi selecionado no passo {best["step"]}, pelo retorno de validação {best["mean_return"]:.2f}.',
      f'No teste, o PPO do zero obteve {resumo['ppo_zero']['success_rate']:.0%} de sucesso. O agente aleatório obteve {resumo["aleatorio"]["success_rate"]:.0%} de sucesso. O DQN obteve {d["success_rate"]:.0%} e retorno médio {d["mean_return"]:.2f}. O PPO inicializado por imitação obteve {m["success_rate"]:.0%} e retorno médio {m["mean_return"]:.2f}. Cada agente teve {n} tentativas com as mesmas posições iniciais. A recompensa continua menos um por ação, então o retorno mede o negativo da duração. Quando há falhas, a média de duração não pode ser chamada de tempo médio para chegar à meta. Cem por cento nestas tentativas não garante sucesso em qualquer situação.',
      f'O gráfico da esquerda mostra o retorno de cada modelo nas mesmas tentativas. As oscilações mostram como as posições iniciais influenciam o resultado. No gráfico da direita subtraí o retorno do DQN do retorno do PPO em cada condição inicial: acima de zero favorece PPO e abaixo favorece DQN. A diferença média foi {dp:.2f}. Os testes medem variação entre episódios de modelos fixos. Para medir variação do treinamento precisaríamos repetir ambos os métodos com várias seeds de treino. O modelo demonstrado recebeu exemplos do DQN. Sua eficiência não pode ser atribuída apenas ao PPO. Não concluímos que PPO é sempre melhor ou pior.',
      'Estes gráficos mostram as tentativas durante o aprendizado, quando ainda existe exploração. Os pontos são episódios e a linha suaviza a média de cinquenta episódios. A curva pode ser diferente da validação porque a validação não sorteia ações para explorar. Agora vou carregar os pesos salvos do PPO e mostrar três tentativas. Não há aprendizado nessa demonstração. O vídeo também foi gravado de uma execução real e serve como alternativa se a janela não abrir.'
    ]
    for s,f in zip(specs,falas):s['fala']=f
    (out/'slides_conteudo.json').write_text(json.dumps(specs,indent=2,ensure_ascii=False),encoding='utf-8')
    (out/'FALAS_DOS_SLIDES.md').write_text('\n\n'.join(f'## Slide {i+1} — {s["title"]}\n\n{s["fala"]}' for i,s in enumerate(specs)),encoding='utf-8')
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    # DejaVu costuma estar no matplotlib também no Windows.
    fontpath=Path(matplotlib.get_data_path())/'fonts/ttf'
    pdfmetrics.registerFont(TTFont('DejaVu',str(fontpath/'DejaVuSans.ttf')))
    pdfmetrics.registerFont(TTFont('DejaVuB',str(fontpath/'DejaVuSans-Bold.ttf')))
    c=canvas.Canvas(str(out/'Apresentacao_Desafio3.pdf'),pagesize=(960,540))
    for s in specs:
        c.setFillColorRGB(1,1,1);c.rect(0,0,960,540,fill=1,stroke=0)
        c.setFillColorRGB(.08,.13,.2);c.setFont('DejaVuB',25);c.drawString(38,492,s['title'])
        if 'image' in s:c.drawImage(str(g/s['image']),35,86,width=890,height=350,preserveAspectRatio=True,anchor='c')
        else:
            y=425;c.setFont('DejaVu',18)
            for text in s['body']:
                for line in textwrap.wrap(text,87):c.drawString(40,y,line);y-=24
                y-=12
        c.setFont('DejaVu',11);c.setFillColorRGB(.25,.30,.36)
        for j,line in enumerate(textwrap.wrap(s['footer'],126)):c.drawString(38,43-j*16,line)
        c.showPage()
    c.save()
    print('Graficos, falas e PDF:',out)
if __name__=='__main__':main()
