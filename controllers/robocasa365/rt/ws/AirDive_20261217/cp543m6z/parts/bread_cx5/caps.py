"""Which skill serves a step. Text only. Three answers: 'have' an existing skill as it was frozen, 'here' the same skill
widened in this folder, otherwise the name of the missing skill."""
import re
from split import split
SMALL='counter plate sink drawer toaster'.split()
CLOSED={'cabinet','fridge','freezer','microwave','dishwasher','toaster oven'}
VESSELS=re.compile(r'\b(pan|kettle|bowls?|basket|tray|colander|container|pot|plate|cup|mug)\b')
def need(s):
    """-> (level, name)"""
    if s['do']=='set':
        k=(s['what'],s['state'])
        have={('faucet','on'):'faucet',('microwave','on'):'microwave start',('toaster oven','close'):'oven door',('fridge','close'):'fridge door',('cabinet','open'):'cabinet doors',
              ('drawer','open'):'drawer',('dishwasher rack','in'):'rack',('dishwasher rack','out'):'rack',('kettle','on'):'kettle lever',('burner','off'):'burner off',('stand mixer head','open'):'mixer'}
        if k in have:return 'have',have[k]
        return {('burner','on'):'turn a burner on',('coffee machine','on'):'press the coffee machine button',('toaster','on'):'press the toaster lever',('toaster oven','on'):'turn the toaster oven timer',
                ('microwave','close'):'close a side-hinged or drop door (microwave, dishwasher, cabinet)',('dishwasher','close'):'close a side-hinged or drop door (microwave, dishwasher, cabinet)',
                ('cabinet','close'):'close a side-hinged or drop door (microwave, dishwasher, cabinet)',('microwave','open'):'open the microwave'}.get(k,'other device: %s %s'%k),None
    if s['do']=='act':
        v=s['verb']
        if v=='wait for':return 'here','wait'
        if v in('pour','sweep spout'):return 'have','faucet sweep'
        return {'navigate to':'drive to a named place','dump':'tip a vessel','sort':'sort objects by class'}.get(v,'use a held tool (stir, scrub)'),None
    i,a,b=s['item'],s['src'],s['dst']
    if i=='mug'and a=='counter'and b=='coffee machine':return 'have','mug'
    if i in('wine','bottle')and a=='counter'and b=='cabinet':return 'have','shelf'
    held=bool(VESSELS.search(i))and i not in('condiment bottle','bottle')and not(re.fullmatch(r'(?:[a-z]+ )?(?:cup|mug)',i)and'cabinet'in(a or'',(b or'').split()[-1]))      # one hand holds a cup or mug by its wall or handle
    if a=='cabinet'and b in('plate','bowl','pan','counter','cutting board')and not held:return 'here','out of an enclosure'
    if a in('counter',None)and b=='freezer'and i.endswith('container'):return 'here','vessel into an enclosure'
    if a in('counter',None)and b in('cabinet','beside in cabinet')and not held and i!='all objects':return 'here','into an enclosure'
    if a in CLOSED:return 'take an object out of a cabinet, fridge or freezer',None
    if b in CLOSED or b.startswith('beside in'):return 'put an object into a cabinet, fridge, freezer or oven',None
    if i=='all objects':return 'sort objects by class',None
    if VESSELS.search(i)and not re.search(r'\bcup\b.*measur|measuring',i):return 'grasp and carry a pan, kettle, bowl, basket, tray or colander',None
    if s.get('each'):return 'one object to each of several vessels',None
    if a in('plate','sink','drawer','toaster')and b in('plate','bowl','pan','counter'):return 'have','pick'
    if a in SMALL+[None]and b in('plate','bowl','pan','counter','cutting board','sink','under spout'):return 'here','pick, wider'
    if a=='bowl'or a=='ice bowl':return 'take an object out of a bowl',None
    if b in('burner','stove'):return 'place on a burner',None
    return 'place into a narrow or other vessel (glass, pot, scale, colander, group)',None
WHOLE=[('rinse',r'turn on the sink and man(?:eu|uev|euv)er the spout to wash all locations of the sink basin'),('board',r'pick up the sponge from the counter and clean the cutting board by briefly scrubbing or pressing down on the cutting board\. once finished, release the sponge'),
       ('kettle',r'press down the lever to turn on the electric kettle')]
def route(text):
    """dict(level, steps, needs). level: 'whole' one frozen skill owns the sentence, 'have', 'here' or 'missing'."""
    t=' '.join(text.casefold().split()).strip(' .');r=split(text)
    for n,p in WHOLE:
        if re.fullmatch(p,t.replace('manuever','maneuver')):return dict(level='whole',skill=n,steps=r['steps'],needs=[])
    if r['unparsed']or not r['steps']:return dict(level='missing',steps=r['steps'],needs=['sentence not understood'],unparsed=r['unparsed'])
    n=[need(s)for s in r['steps']];miss=[a for a,b in n if a not in('have','here')]
    places={x for s in r['steps']if s['do']=='move'for x in(s['src'],s['dst'])if x in CLOSED|{'toaster','sink','burner','stove','coffee machine','dining counter','under spout'}}
    places|={s['what']for s in r['steps']if s['do']=='set'}
    if 'dining counter'in text.casefold() and places-{'dining counter'}:miss.append('drive between two work places')
    elif len({dict(faucet='sink',stove='burner').get(p,p).replace('under spout','sink')for p in places})>1:miss.append('drive between two work places')
    return dict(level='missing'if miss else'here'if any(a=='here'for a,b in n)else'have',steps=r['steps'],needs=miss,uses=[b for a,b in n if b])
