"""Treino real PPO-Clip + GAE, via Stable-Baselines3 2.7.1, com Conv1D própria.
O algoritmo completo executado está na biblioteca; ver estudar_ppo.py para as contas.
"""
import argparse, csv, json, time, platform, hashlib
from pathlib import Path
import numpy as np
import torch
import gymnasium
import stable_baselines3
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.logger import configure
from ambiente import criar_env, FeaturesConv1D

class Registrar(BaseCallback):
    def __init__(self, out, freq):
        super().__init__(); self.out=out; self.freq=freq; self.proxima=freq
        self.melhor=-float('inf'); self.env=criar_env(); self.inicio=time.perf_counter()
        self.fv=(out/'validacao.csv').open('w',newline='',encoding='utf-8')
        self.ft=(out/'treino.csv').open('w',newline='',encoding='utf-8')
        self.v=csv.writer(self.fv);self.t=csv.writer(self.ft)
        self.v.writerow(['step','mean_return','success_rate','elapsed_seconds'])
        self.t.writerow(['step','return','length','success'])
    def avaliar(self):
        # Mesmo protocolo de validação do DQN. Sem amostragem ou atualização.
        retornos=[];sucessos=[]
        for seed in range(10000,10010):
            s,_=self.env.reset(seed=seed); total=0
            while True:
                a,_=self.model.predict(s,deterministic=True)
                s,r,t,u,_=self.env.step(int(a));total+=r
                if t or u: retornos.append(total);sucessos.append(t);break
        media=float(np.mean(retornos));success=float(np.mean(sucessos))
        self.v.writerow([self.num_timesteps,media,success,time.perf_counter()-self.inicio]);self.fv.flush()
        if media>self.melhor and (self.num_timesteps>0 or not getattr(self.model,'inicializado_por_imitacao',False)):
            self.melhor=media
            self.model.save(self.out/'melhor_modelo')
            self.model.get_vec_normalize_env().save(self.out/'normalizacao.pkl')
            (self.out/'melhor.json').write_text(json.dumps(dict(step=self.num_timesteps,mean_return=media,success_rate=success),indent=2))
        print(f'VALIDACAO passo={self.num_timesteps} retorno={media:.1f} sucesso={success:.0%} melhor={self.melhor:.1f}',flush=True)
    def _on_training_start(self): self.avaliar()
    def _on_step(self):
        for info in self.locals['infos']:
            ep=info.get('episode')
            if ep: self.t.writerow([self.num_timesteps,ep['r'],ep['l'],int(info.get('is_success',False))])
        return True
    def _on_rollout_start(self):
        # Depois da atualização anterior. Nunca interromper um rollout pela avaliação.
        if self.num_timesteps>=self.proxima:
            self.avaliar()
            self.proxima=(self.num_timesteps//self.freq+1)*self.freq
        if self.num_timesteps>=250000 and not (self.out/'modelo_250k.zip').exists():
            self.model.save(self.out/'modelo_250k')
    def _on_training_end(self):
        self.avaliar();self.fv.close();self.ft.close();self.env.close()

class Sucesso(gymnasium.Wrapper):
    def step(self,a):
        s,r,t,u,i=self.env.step(a)
        if t or u:i['is_success']=bool(t)
        return s,r,t,u,i

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--saida',default='runs/meu_ppo');p.add_argument('--passos',type=int,default=1000000)
    p.add_argument('--imitar-dqn',default=None);p.add_argument('--entropia',type=float,default=0.01);p.add_argument('--seed',type=int,default=42);p.add_argument('--avaliar-a-cada',type=int,default=10000)
    a=p.parse_args();out=Path(a.saida)
    if a.passos<256 or a.seed<0 or a.avaliar_a_cada<256:p.error('Passos/frequência >=256 e seed >=0.')
    if out.exists() and any(out.iterdir()):p.error('Pasta ocupada. Use outra --saida para preservar o treino.')
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    config=dict(env='MountainCar-v0',steps_requested=a.passos,seed=a.seed,n_envs=16,n_steps=16,
        gamma=.99,gae_lambda=.98,clip_range=.2,learning_rate=.0003,batch_size=64,n_epochs=4,
        ent_coef=a.entropia,target_kl=.03,features='Conv1D temporal, 2 canais x 8 instantes, 64 features',
        imitation_dqn=a.imitar_dqn,imitation_episodes=100 if a.imitar_dqn else 0,reward_shaping=False,reward_normalization=True,observation_normalization='fixed physical bounds',
        evaluation_reward='original -1',validation_seeds=list(range(10000,10010)),eval_every=a.avaliar_a_cada)
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    # Monitor registra a recompensa original ANTES da normalização do treino.
    env=DummyVecEnv([lambda:Monitor(Sucesso(criar_env())) for _ in range(16)])
    env=VecNormalize(env,norm_obs=False,norm_reward=True,gamma=.99)
    model=PPO('MlpPolicy',env,seed=a.seed,device='cpu',n_steps=16,batch_size=64,n_epochs=4,
              gamma=.99,gae_lambda=.98,learning_rate=.0003,clip_range=.2,ent_coef=a.entropia,target_kl=.03,
              policy_kwargs=dict(features_extractor_class=FeaturesConv1D,net_arch=dict(pi=[64,64],vf=[64,64])),verbose=0)
    # MlpPolicy nomeia a classe ator-crítico. O extrator foi substituído pela Conv1D acima.
    if a.imitar_dqn:
        from imitar import inicializar_por_demonstracoes
        inicializar_por_demonstracoes(model,a.imitar_dqn,out)
    model.set_logger(configure(str(out),['csv']))
    cb=Registrar(out,a.avaliar_a_cada);start=time.perf_counter();interrupted=False
    try:model.learn(total_timesteps=a.passos,callback=cb)
    except KeyboardInterrupt:
        interrupted=True;print('Interrompido; preservando último estado. Use o melhor modelo já validado.')
        cb.fv.close();cb.ft.close();cb.env.close()
    finally:
        model.save(out/'ultimo_modelo');env.save(out/'normalizacao_final.pkl');env.close()
        meta=dict(elapsed_seconds=time.perf_counter()-start,steps_completed=model.num_timesteps,interrupted=interrupted,
                  python=platform.python_version(),platform=platform.platform(),torch=str(torch.__version__),
                  gymnasium=gymnasium.__version__,stable_baselines3=stable_baselines3.__version__,numpy=np.__version__,
                  origin='Executed training in this environment',feature_parameters=sum(p.numel() for p in model.policy.features_extractor.parameters()),
                  parameters=sum(p.numel() for p in model.policy.parameters()))
        (out/'execucao.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
        print('Concluido:',out/'melhor_modelo.zip',flush=True)
if __name__=='__main__':main()
