"""What a noun usually looks like: colour and shape words, general vocabulary, not a list of tasks. Used only to choose between measured candidates."""
import colorsys,re
import numpy as np
G,Y,O,R,P,B,W,K='green','yellow','orange','red','purple','brown','white','black'
COLOUR=dict(lettuce=G,broccoli=G,cucumber=G,lime=G,kiwi=G,avocado=G,spinach=G,banana=Y,lemon=Y,cheese=Y,corn=Y,orange=O,tangerine=O,carrot=O,peach=O,squash=O,mango=O,
 tomato=R,strawberry=R,apple=R,shrimp=O,steak=R,meat=R,ham=R,eggplant=P,onion=P,potato=B,croissant=B,bread=B,baguette=B,mushroom=B,sausage=R,bun=B,garlic=W,egg=W)
HUE={G:(60,170),Y:(38,66),O:(14,42),R:(-22,16),P:(255,340),B:(12,48)}
LONG=set('knife spoon spatula ladle whisk skewer straw cucumber carrot baguette banana peeler'.split())
def words(p):return re.findall('[a-z]+',p.casefold())
def colour(rgb,name):
    """Share of pixels with the usual colour of the noun. Brown and red need less saturation than bright food."""
    c=next((COLOUR[w]for w in reversed(words(name))if w in COLOUR),None)
    if c is None or len(rgb)==0:return None
    h=np.array([colorsys.rgb_to_hsv(*(x/255.))for x in np.asarray(rgb,float)[:400]]);d=h[:,0]*360;s,v=h[:,1],h[:,2]
    if c==W:return float(((s<.25)&(v>.55)).mean())
    lo,hi=HUE[c];d=np.where(d>hi+20,d-360,d);return float(((d>=lo)&(d<=hi)&(s>.18)&(v>.10)).mean())
def extent(p):
    q=p[:,:2]-p[:,:2].mean(0);w=np.linalg.svd(q-0,full_matrices=False)[2];a=np.subtract(*np.quantile(q@w.T,[.97,.03],axis=0));return float(a[0]),float(a[1])
def score(c,name):
    """Higher fits better. None when the noun says nothing that can be measured."""
    t,n=0.,0;k=colour(c.get('rgb',[]),name)
    if k is not None:t+=k;n+=1
    if any(w in LONG for w in words(name)):
        a,b=extent(c['pts']);t+=min(1.,max(0.,(a/max(b,.012)-1.3)/2.5));n+=1
    return t/n if n else None
def choose(cands,name,note):
    s=[score(c,name)for c in cands];note['look']=[None if x is None else round(x,2)for x in s]
    if any(x is None for x in s):return None
    o=np.argsort(s)[::-1]
    if len(s)>1 and s[o[0]]>.5 and s[o[1]]>s[o[0]]-.15:
        # Equal colour: food lies low in its dish, the leaves of a potted plant stand above the pot.
        t=[i for i in o if s[i]>s[o[0]]-.15];z=[float(np.median(cands[i]['pts'][:,2]))for i in t];k=np.argsort(z);note['heights']=[round(x,3)for x in z]
        return cands[t[k[0]]]if z[k[1]]-z[k[0]]>.03 else None
    return cands[o[0]]if s[o[0]]>.35 and(len(s)==1 or s[o[0]]>s[o[1]]+.15)else None
# "the appropriate cutting tool for cutting the X skin": everyday kitchen knowledge, thin even skins are peeled, bulbs and florets are cut.
PEEL=set('potato carrot cucumber eggplant squash apple pear mango'.split())
def tool(name):
    w=words(name)
    if 'tool'not in w:return None
    return 'peeler'if any(x in PEEL for x in w)else 'knife'
SHORT={'peeler':0,'knife':1}
def pair(cands,item,other,note):
    """Two tools told apart by length. A lone one is taken only when its length is typical for the wanted tool."""
    L=[extent(c['pts'])for c in cands];note['lengths']=[[round(a,3),round(b,3)]for a,b in L]
    k=[i for i,(a,b)in enumerate(L)if a>.08 and a/max(b,.01)>1.6]
    if not k:return None
    k.sort(key=lambda i:L[i][0]);long=SHORT[item]>SHORT[other]
    if len(k)==1:return cands[k[0]]if(L[k[0]][0]>.20)==long and not .165<L[k[0]][0]<.20 else None
    a,b=(k[-1],k[-2])if long else(k[0],k[1]);r=max(L[a][0],L[b][0])/min(L[a][0],L[b][0]);return cands[a]if r>1.12 else None
