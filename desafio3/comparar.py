"""Reavalia DQN, PPO e aleatório nas MESMAS 100 seeds; não seleciona modelos no teste."""
import argparse,csv,json,hashlib,sys
from pathlib import Path
import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import PPO
from ambiente import criar_env
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'desafio2'))
from dqn import load_model
from avaliar import summarize

def avaliar(nome,modelo,seeds):
    env=criar_env() if nome.startswith('ppo') else gym.make('MountainCar-v0')
    rng=np.random.default_rng(12345);rows=[]
    for ep,seed in enumerate(seeds,1):
        s,_=env.reset(seed=seed);x=float(env.unwrapped.state[0]);total=0;length=0
        while True:
            if nome=='aleatorio':a=int(rng.integers(3))
            elif nome=='dqn':a=modelo.action(s)
            else:a=int(modelo.predict(s,deterministic=True)[0])
            s,r,t,u,_=env.step(a);total+=r;length+=1
            if t or u:
                rows.append(dict(agent=nome,episode=ep,seed=seed,initial_position=x,return_=total,length=length,success=int(t),truncated=int(u)))
                rows[-1]['return']=rows[-1].pop('return_');break
    env.close();return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ppo',default='runs/referencia_ppo');p.add_argument('--dqn',default='../desafio2/runs/meu_treino')
    p.add_argument('--ppo-zero',default='runs/ppo_do_zero');p.add_argument('--saida',default='resultados');p.add_argument('--episodios',type=int,default=100)
    a=p.parse_args();out=Path(a.saida);out.mkdir(parents=True,exist_ok=True)
    if not 1<=a.episodios<=10000:p.error('episodios deve estar entre 1 e 10000')
    torch.set_num_threads(1)
    dqn,cp=load_model(Path(a.dqn)/'melhor_modelo.pt');ppo=PPO.load(Path(a.ppo)/'melhor_modelo.zip',device='cpu')
    ppo_zero=PPO.load(Path(a.ppo_zero)/'melhor_modelo.zip',device='cpu')
    seeds=range(20000,20000+a.episodios);all_rows=[];summary={}
    for name,m in [('aleatorio',None),('dqn',dqn),('ppo',ppo),('ppo_zero',ppo_zero)]:
        rows=avaliar(name,m,seeds);all_rows+=rows;summary[name]=summarize(rows)
        print(name,summary[name],flush=True)
    for i in range(a.episodios):
        assert len({all_rows[i+j*a.episodios]['initial_position'] for j in range(4)})==1
    with (out/'avaliacao.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
    # Diferença pareada, positiva = PPO teve retorno maior. IC reamostra episódios, NÃO treinos.
    d=np.array([r['return'] for r in all_rows if r['agent']=='dqn'])
    v=np.array([r['return'] for r in all_rows if r['agent']=='ppo'])
    diff=v-d;rng=np.random.default_rng(20261201)
    boot=diff[rng.integers(0,len(diff),(10000,len(diff)))].mean(axis=1)
    summary['paired_difference']=dict(mean=float(diff.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),
       note='PPO menos DQN; bootstrap de episódios pareados. Não representa variabilidade entre treinamentos.')
    summary['protocol']=dict(seed_start=20000,episodes=a.episodios,reward='original -1',time_limit=200,
       training_updates=False,ppo_path=str(Path(a.ppo).resolve()),dqn_path=str(Path(a.dqn).resolve()),
       ppo_zero_sha256=hashlib.sha256((Path(a.ppo_zero)/'melhor_modelo.zip').read_bytes()).hexdigest(),
       ppo_sha256=hashlib.sha256((Path(a.ppo)/'melhor_modelo.zip').read_bytes()).hexdigest(),
       dqn_sha256=hashlib.sha256((Path(a.dqn)/'melhor_modelo.pt').read_bytes()).hexdigest(),
       limitation='PPO principal usa imitacao do DQN antes de PPO. PPO do zero separado. Entradas, orçamento e normalizacao diferem. Nao e comparacao independente de algoritmos.')
    (out/'resumo.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
if __name__=='__main__':main()
