"""Experimento separado: clonagem de comportamento do DQN antes do PPO.
Aula 7 (versão estendida): imitação. Não equivale a PPO independente do zero.
"""
import sys,json,hashlib,csv
from pathlib import Path
import numpy as np
import torch
from ambiente import criar_env

def inicializar_por_demonstracoes(model,dqn_path,out):
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'desafio2'))
    from dqn import load_model
    teacher,_=load_model(dqn_path);env=criar_env();obs=[];acts=[]
    for seed in range(40000,40100):
        s,_=env.reset(seed=seed)
        while True:
            raw=np.asarray(env.unwrapped.state,dtype=np.float32)
            a=teacher.action(raw);obs.append(s.copy());acts.append(a)
            s,r,t,u,_=env.step(a)
            if t or u:break
    env.close();x=torch.tensor(np.array(obs));y=torch.tensor(acts,dtype=torch.long)
    optimizer=torch.optim.Adam(model.policy.parameters(),lr=.001)
    rows=[]
    for epoch in range(1,31):
        order=torch.randperm(len(y));losses=[]
        for indices in order.split(256):
            distribution=model.policy.get_distribution(x[indices])
            loss=-distribution.log_prob(y[indices]).mean()
            optimizer.zero_grad();loss.backward();optimizer.step();losses.append(loss.item())
        with torch.no_grad():accuracy=(model.policy.get_distribution(x).distribution.probs.argmax(1)==y).float().mean().item()
        rows.append(dict(epoch=epoch,loss=float(np.mean(losses)),accuracy=accuracy))
        if epoch%10==0:print(f'IMITACAO epoca={epoch} acuracia treino={accuracy:.1%}',flush=True)
    with (out/'imitacao.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    model.inicializado_por_imitacao=True
    model.save(out/'inicial_imitacao')
    (out/'imitacao.json').write_text(json.dumps(dict(teacher_sha256=hashlib.sha256(Path(dqn_path).read_bytes()).hexdigest(),
        seeds=[40000,40099],teacher_episodes=100,teacher_interactions=len(y),epochs=30,source='DQN teacher demonstrations',
        note='Acuracia no conjunto de imitacao nao e taxa de sucesso. Melhor PPO so e salvo apos atualizacoes PPO.'),indent=2))
