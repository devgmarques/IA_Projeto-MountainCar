"""Demonstração sem aprendizado, com vídeo opcional gravado da execução real."""
import argparse,json,time
from pathlib import Path
import torch
from stable_baselines3 import PPO
from ambiente import criar_env

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--modelo',default='runs/referencia_ppo/melhor_modelo.zip')
    p.add_argument('--episodios',type=int,default=3);p.add_argument('--seed',type=int,default=30000)
    p.add_argument('--video',default=None);a=p.parse_args()
    if a.episodios<=0 or a.seed<0:p.error('episodios > 0 e seed >= 0')
    torch.set_num_threads(1);model=PPO.load(a.modelo,device='cpu')
    metodo = 'Imitacao + PPO' if getattr(model, 'inicializado_por_imitacao', False) else 'PPO do zero'
    env=criar_env('rgb_array' if a.video else 'human');writer=None;rows=[]
    if a.video:
        import imageio.v2 as imageio
        from PIL import Image,ImageDraw
        path=Path(a.video);path.parent.mkdir(parents=True,exist_ok=True)
        writer=imageio.get_writer(path,fps=30,codec='libx264',macro_block_size=1)
    try:
        for ep in range(a.episodios):
            s,_=env.reset(seed=a.seed+ep);total=0;steps=0
            while True:
                if writer:
                    im=Image.fromarray(env.render());draw=ImageDraw.Draw(im)
                    draw.rectangle((0,0,600,24),fill='white')
                    draw.text((8,6),f'{metodo} + Conv1D | tentativa {ep+1} | seed {a.seed+ep} | passos {steps}',fill='black')
                    writer.append_data(__import__('numpy').asarray(im))
                act=int(model.predict(s,deterministic=True)[0]);s,r,t,u,_=env.step(act)
                total+=r;steps+=1
                if t or u:
                    status='SUCESSO' if t else 'LIMITE DE PASSOS'
                    print(f'Tentativa {ep+1} | seed {a.seed+ep} | {status} | passos={steps} | retorno={total:.0f}')
                    rows.append(dict(seed=a.seed+ep,steps=steps,return_=total,success=bool(t)))
                    if writer:
                        im=Image.fromarray(env.render());draw=ImageDraw.Draw(im)
                        draw.rectangle((0,0,600,28),fill='white');draw.text((8,8),f'{status} | passos={steps} | retorno={total:.0f}',fill='black')
                        for _ in range(30):writer.append_data(__import__('numpy').asarray(im))
                    break
    finally:
        env.close()
        if writer:writer.close()
    if a.video:Path(a.video).with_suffix('.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
