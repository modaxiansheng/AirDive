"""Frozen Qwen2.5-VL-3B, FP32, one CPU core, for naming large things in a whole picture.
Modes: 'there' (is there an X in this picture: logit yes - logit no), 'middle' (X in the middle of this crop), 'box' (one box, greedy, short answer),
'which' (which of these names is the thing in the middle of this crop).
As a script it is a line server like casa_enclose/names.py. Input is the picture and the noun of the instruction, nothing else."""
import sys,json,io,base64
def an(n):return('an 'if n[:1]in'aeiou'else'a ')+n
ASK=dict(there=lambda n:f'Is there {an(n)} in this picture? Answer yes or no.',middle=lambda n:f'Is there {an(n)} in the middle of this picture? Answer yes or no.')
PRE='```json\n[\n\t{"bbox_2d": ['
class Judge:
    def __init__(self,weights):
        import torch
        from transformers import Qwen2_5_VLForConditionalGeneration,AutoProcessor
        torch.set_num_threads(1);torch.set_num_interop_threads(1);self.t=torch
        self.p=AutoProcessor.from_pretrained(weights,local_files_only=True)
        self.m=Qwen2_5_VLForConditionalGeneration.from_pretrained(weights,local_files_only=True,torch_dtype=torch.float32,attn_implementation='sdpa',use_safetensors=True).eval().requires_grad_(False)
        k=self.p.tokenizer;one=lambda w:k.encode(w,add_special_tokens=False)[0];self.yes=[one('Yes'),one('yes')];self.no=[one('No'),one('no')]
        v=self.m.visual if hasattr(self.m,'visual')else self.m.model.visual;f=v.forward;self.memo={}
        def cached(x,*a,**kw):
            key=(tuple(x.shape),float(x.sum()),float(x.abs().sum()))
            if key not in self.memo:self.memo.clear();self.memo[key]=f(x,*a,**kw)
            return self.memo[key]
        v.forward=cached
    def inputs(self,img,text,pre=''):
        msg=[{'role':'user','content':[{'type':'image'},{'type':'text','text':text}]}]
        return self.p(text=[self.p.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)+pre],images=[img],return_tensors='pt')
    def yesno(self,img,names,mode):
        out=[]
        for n in names:
            with self.t.inference_mode():l=self.m(**self.inputs(img,ASK[mode](n)),use_cache=False).logits[0,-1].float()
            out.append(float(self.t.logsumexp(l[self.yes],0)-self.t.logsumexp(l[self.no],0)))
        return out
    def box(self,img,name,limit=22):
        """Four pixel numbers in the units of the picture that was sent, or None."""
        import re
        x=self.inputs(img,f'Locate the {name} in the picture, output its bbox coordinates using JSON format.',PRE)
        with self.t.inference_mode():o=self.m.generate(**x,max_new_tokens=limit,do_sample=False)
        s=self.p.tokenizer.decode(o[0,x['input_ids'].shape[1]:]);g=re.findall(r'\d+',s.split(']')[0])
        gw=x['image_grid_thw'][0];W,H=int(gw[2])*14,int(gw[1])*14
        if len(g)<4:return None
        a=[int(q)for q in g[:4]];return [a[0]*img.width/W,a[1]*img.height/H,a[2]*img.width/W,a[3]*img.height/H]
    def which(self,img,names):
        """One lettered question over all names, asked in two orders. Mean log-probability per name."""
        tot=[0.]*len(names);L='ABCDEFGHIJKL';k=self.p.tokenizer
        for order in(list(range(len(names))),list(range(len(names)))[::-1]):
            q='What is the object in the middle of this picture?\n'+'\n'.join(f'{L[i]}. {names[o]}'for i,o in enumerate(order))+'\nAnswer with one letter.'
            with self.t.inference_mode():l=self.m(**self.inputs(img,q),use_cache=False).logits[0,-1].float()
            l=l[[k.encode(L[i],add_special_tokens=False)[0]for i in range(len(names))]].log_softmax(0)
            for i,o in enumerate(order):tot[o]+=float(l[i])/2
        return tot
    def score(self,img,names):
        """The one call of every host. The kind of question stands before the noun, 'there:sink', 'box:sink', 'which:sink'; without it 'middle' is meant."""
        q=[n.split(':',1)if':'in n else['middle',n]for n in names];mode=q[0][0];names=[n for _,n in q];assert all(m==mode for m,_ in q)
        return self.which(img,names)if mode=='which'else [self.box(img,n)for n in names]if mode=='box'else self.yesno(img,names,mode)
    def choose(self,img,names):return self.score(img,names)
class Local:
    """The model in a second process on the same core."""
    def __init__(self,python,args,script,weights,err):
        import subprocess
        self.log=[];self.up=False;self.p=subprocess.Popen([python,*args,'-Bu',script,weights],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(err,'x'),text=True)
    def _read(self):
        l=self.p.stdout.readline()
        if not l:raise RuntimeError('name judge exited')
        return json.loads(l)
    def __call__(self,img,nouns,mode='there'):
        import time
        t=time.time()
        if not self.up:self.up=self._read()['ready']
        b=io.BytesIO();img.save(b,'PNG');self.p.stdin.write(json.dumps(dict(image=base64.b64encode(b.getvalue()).decode(),names=[mode+':'+n for n in nouns]))+chr(10));self.p.stdin.flush()
        s=self._read()['score'];self.log.append([mode,list(nouns),s,round(time.time()-t,1)]);return s
    def close(self):
        self.p.stdin.close()
        try:self.p.wait(10)
        except Exception:self.p.terminate()
def main(weights):
    from PIL import Image
    keep=sys.stdout;sys.stdout=sys.stderr;j=Judge(weights);say=lambda **k:print(json.dumps(k),file=keep,flush=True);say(ready=True)
    for l in sys.stdin:
        d=json.loads(l);say(score=j.score(Image.open(io.BytesIO(base64.b64decode(d['image']))).convert('RGB'),d['names']))
if __name__=='__main__':main(sys.argv[1])
