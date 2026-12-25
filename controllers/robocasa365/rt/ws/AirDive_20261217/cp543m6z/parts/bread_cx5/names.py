"""Named-object check with the frozen Qwen2.5-VL-3B, FP32, one CPU core. Input: image crops and the noun from the instruction.
As a script it is a line server: {"image": base64 png, "names": [...]} -> {"score": [logit yes - logit no, ...]}."""
import sys,json,io,base64
def ask(name):
    a='an'if name[:1]in'aeiou'else'a';return f'Is there {a} {name} in the middle of this picture? Answer yes or no.'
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
    def score(self,img,names):
        out=[]
        for n in names:
            msg=[{'role':'user','content':[{'type':'image'},{'type':'text','text':ask(n)}]}]
            x=self.p(text=[self.p.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)],images=[img],return_tensors='pt')
            with self.t.inference_mode():l=self.m(**x,use_cache=False).logits[0,-1].float()
            out.append(float(self.t.logsumexp(l[self.yes],0)-self.t.logsumexp(l[self.no],0)))
        return out
    def choose(self,img,names):
        """One question with lettered answers, asked twice with the order reversed. Mean log-probability per noun."""
        tot=[0.]*len(names)
        for order in(list(range(len(names))),list(range(len(names)))[::-1]):
            L='ABCDEFGH';q='What is the object in the middle of this picture?'+chr(10)+chr(10).join(f'{L[k]}. {names[o]}'for k,o in enumerate(order))+chr(10)+'Answer with one letter.'
            msg=[{'role':'user','content':[{'type':'image'},{'type':'text','text':q}]}];x=self.p(text=[self.p.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)],images=[img],return_tensors='pt')
            with self.t.inference_mode():l=self.m(**x,use_cache=False).logits[0,-1].float()
            l=l[[self.p.tokenizer.encode(L[k],add_special_tokens=False)[0]for k in range(len(names))]].log_softmax(0)
            for k,o in enumerate(order):tot[o]+=float(l[k])/2
        return tot
def crop(rgb,uv,size=224,pad=1.8,least=36):
    """Square window around projected pixels, enlarged. uv is Nx2 in pixel units."""
    import numpy as np
    from PIL import Image
    lo,hi=np.quantile(uv,[.02,.98],axis=0);c=(lo+hi)/2;s=max(least,pad*float((hi-lo).max()))/2
    return Image.fromarray(rgb).crop((round(c[0]-s),round(c[1]-s),round(c[0]+s),round(c[1]+s))).resize((size,size),Image.Resampling.BICUBIC)
REFUSE=0.                  # set from recorded views labelled by eye, before the frozen batch; see README
def decide(judge,rgb,uv,leg):
    """Does the close-up make the model more, or less, willing to say the named thing is there than a grey picture does?
    Weak evidence: it stops clear mismatches only. A pass is not a proof of identity."""
    from PIL import Image
    item=noun(leg['item']);im=crop(rgb,uv,224,3.,150);a=float(judge(im,[item],'score')[0]);b=float(judge(Image.new('RGB',(224,224),(127,)*3),[item],'score')[0])
    return dict(noun=item,seen_score=round(a,2),blank_score=round(b,2),gain=round(a-b,2),verdict=bool(a-b>REFUSE))
def noun(item):return'slice of bread'if item=='toasted item'else item
class Local:
    """The judge in a second process on the same core. It loads while the arm moves, so it does not delay the first motion."""
    def __init__(self,python,args,script,weights,err):
        import subprocess
        self.log=[];self.up=False;self.p=subprocess.Popen([python,*args,'-Bu',script,weights],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(err,'x'),text=True)
    def _read(self):
        l=self.p.stdout.readline()
        if not l:raise RuntimeError('name judge exited')
        return json.loads(l)
    def __call__(self,img,nouns,mode='choose'):
        import time
        t=time.time()
        if not self.up:self.up=self._read()['ready']
        b=io.BytesIO();img.save(b,'PNG');self.p.stdin.write(json.dumps(dict(image=base64.b64encode(b.getvalue()).decode(),names=list(nouns),mode=mode))+chr(10));self.p.stdin.flush()
        s=self._read()['score'];self.log.append([list(nouns),s,round(time.time()-t,1)]);return s
    def close(self):
        self.p.stdin.close()
        try:self.p.wait(10)
        except Exception:self.p.terminate()
def main(weights):
    from PIL import Image
    keep=sys.stdout;sys.stdout=sys.stderr;j=Judge(weights);say=lambda **k:print(json.dumps(k),file=keep,flush=True);say(ready=True)
    for l in sys.stdin:
        d=json.loads(l);say(score=(j.choose if d.get('mode')=='choose'else j.score)(Image.open(io.BytesIO(base64.b64decode(d['image']))).convert('RGB'),d['names']))
if __name__=='__main__':main(sys.argv[1])
