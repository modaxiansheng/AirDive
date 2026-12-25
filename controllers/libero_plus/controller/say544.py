"""Turn a paraphrased kitchen command into the canonical wording the frozen 543 skills understand.

Input: the instruction string only. Each rule names a KIND of object by a description of its material, content or
use. `canonical` returns None when no complete, unambiguous command can be assembled; the caller then keeps 543.
"""
import re
NEG=re.compile(r"\b(?:not|never|neither|except|without|instead of|unless|avoid)\b")
FOOD=r"(?:container|package|packet|box|bottle|block|carton|jar|tub|bag|can)"
# Order matters: the most specific description first. Tokens in capitals are atoms, never rewritten again.
RULES=[
 # packages
 (r"(?:"+FOOD+r" (?:containing|with|of|holding|filled with) )?(?:letters? and broth|(?:letter|alphabet)[ -]?(?:themed|shaped)? ?(?:soup|broth|noodles?)(?: (?:mix|can))?)",'SOUP'),
 (r"(?:"+FOOD+r" (?:containing|with|of|holding|filled with) )?(?:solid )?(?:block of )?churned (?:milk|cream|dairy)(?: fat)?|(?:a )?dairy product (?:often |commonly |typically )?used on toast|(?:solid )?(?:yellow )?dairy (?:fat|block)|butter",'BUTTER'),
 (r"(?:rectangular )?(?:"+FOOD+r" (?:containing|with|of|holding|filled with) )?(?:a |the )?(?:thick |soft |creamy |smooth )*(?:spreadable (?:dairy|cheese)(?: product| spread)?|dairy spread(?: used (?:for|in) \w+)?|spread (?:commonly |often )?used on bagels)|cream cheese(?: (?:box|package|packet|container))?",'CHEESE'),
 (r"(?:chocolate|cocoa)(?:[ -](?:based|flavou?red))? (?:pudding|dessert)|dessert (?:made (?:from|of|with)|containing) (?:cocoa|chocolate)(?: and milk(?: solids)?)?",'PUDDING'),
 (r"(?:container of |bottle of )?(?:condiment|liquid|sauce|seasoning|dressing|mixture)(?: [a-z]+){0,8} (?:leafy )?(?:greens|salads?|lettuce)|salad (?:dressing|sauce|condiment)",'DRESSING'),
 (r"(?:"+FOOD+r" of )?(?:citrus|orange)(?:[ -]?(?:based|flavou?red))? (?:beverage|drink|juice|liquid)(?: (?:container|carton))?",'JUICE'),
 (r"(?:condiment|sauce)(?: bottle)?(?: [a-z]+){0,3} (?:grilling|grilled \w+|barbecues?|barbecuing)|(?:bbq|barbecue|barbeque|grilling) (?:sauce|condiment)",'BBQ'),
 (r"(?:red )?(?:condiment|sauce|paste|product) (?:derived|made) from (?:red )?(?:fruits?|tomatoe?s?)|red fruit (?:condiment|sauce)|tomato (?:sauce|puree|paste|condiment)|pureed tomatoe?s?",'TOMATO'),
 (r"red condiment bottle|bottle of red condiment|ketchup(?: bottle)?|tomato ketchup",'KETCHUP'),
 (r"(?:"+FOOD+r" of )?(?:cold |white )*(?:dairy (?:liquid|beverage|drink)|cows? ?(?:beverage|milk|drink)|milk)(?: (?:container|carton|bottle|box))?",'MILK'),
 (r"(?:glass )?(?:container|bottle|vessel) (?:of|holding|containing|with|for) (?:aged |fermented )*(?:grapes?(?: (?:beverage|juice|drink))?|wine)|(?:wine|grape beverage) (?:bottle|container|vessel)",'WINE'),
 # furniture and fixtures
 (r"(?:the )?(?:place|structure|frame ?work|unit|rack|stand|holder|storage (?:structure|frame ?work|unit|rack)) (?:specifically |typically )?(?:designed|meant|intended|made|used)? ?(?:for|to) (?:holding|hold|storing|store|keeping|keep) (?:such (?:items|containers|bottles|things)|wine|(?:wine )?bottles)|wine (?:rack|holder|stand)|(?:bottle )?rack",'RACK'),
 (r"(?:woven|wicker|braided|plaited)(?: \w+)? (?:container|carrier|holder|receptacle|accessory|implement|bin|basket|vessel)(?: (?:designed |used |meant |intended )?for (?:carrying|holding|storing|transporting) \w+)?|carrying container designed for holding groceries|hamper|basket",'BASKET'),
 (r"(?:upper|top|highest)(?:most)? (?:sliding |storage |cabinet |pull ?out )*(?:drawer|compartment|section)",'DRAWERTOP'),
 (r"(?:lower|bottom|lowest|lowermost|bottommost)(?:most)? (?:sliding |storage |cabinet |pull ?out )*(?:drawer|compartment|section)",'DRAWERLOW'),
 (r"(?:middle|central|center) (?:sliding |storage |pull ?out )*(?:drawer|compartment)",'DRAWERMID'),
 (r"(?:kitchen |timber |wooden |wood |elevated |upper |higher )*(?:storage (?:unit|furniture|cabinet)|cupboard|cabinet|chest of drawers|timber (?:construct|structure|unit)|(?:structure|unit|furniture) made of (?:timber|wood))(?: (?:often |typically |commonly )?(?:used|found|meant) (?:for|in) [a-z ]+)?",'CABINET'),
 (r"(?:cooking (?:appliance|range|surface|device|unit)|appliance (?:used |meant |designed )?for cooking|stove ?top|cook ?top|cooker|burner|hob|hot ?plate|stove)",'STOVE'),
 (r"(?:traditional )?(?:italian |espresso |stove ?top )+(?:coffee )?(?:maker|pot|brewer)s?|moka (?:pot|maker)s?|coffee (?:maker|pot|brewer)s?|percolators?",'MOKA'),
 (r"microwave(?: oven)?|(?:appliance|oven) (?:used )?for (?:heating|reheating)(?: food)?",'MICROWAVE'),
 (r"(?:collection of )?(?:(?:written|printed|bound|paper) )+pages(?: bound together)?(?: for reading)?|(?:bound )?(?:reading material|volume)|book",'BOOK'),
 # crockery: supports and small dishes before the generic bowl and plate descriptions
 (r"(?:box|container|package|bag|tin) (?:of|holding|with|for|containing|filled with) (?:baked |sweet |crunchy )*(?:treats|sweets|cookies|biscuits|goods)|(?:cookies?|biscuits?)(?: (?:box|container|package|packet|tin))?",'COOKIE'),
 (r"small (?:glazed |white |round |ceramic |porcelain |baking )*(?:ceramic|baking|porcelain|glazed|round)? ?(?:dish|holder|cup|container|bowl)(?: (?:used|meant|designed) (?:typically |usually )?for baking)?|ramekin|ramequin|souffle dish",'RAMEKIN'),
 (r"(?:dark|black)(?:ly)?(?:[ -]?(?:hued|colou?red|toned|shaded))?(?: (?:mixing|round(?:ed)?|circular|curved|concaved?|ceramic|food|deep|serving|kitchen))* (?:bowls?|container|vessel|receptacle|dish|basin)(?: for (?:containing|holding) food(?: items)?)?",'DARKBOWL'),
 (r"(?:left(?:most|ward|hand)?|right(?:most|ward|hand)?) (?:flat |ceramic |round |circular )*(?:plate|dish|platter|saucer)(?: (?:specifically )?(?:designed|designated|used|meant|intended)? ?for [a-z]+(?: (?:food|meals))?)?",'SIDEPLATE'),
 (r"(?:flat(?:ware)?|dinner|serving|dining)(?: (?:typically|usually|round|circular|ceramic|serving|dining|dinner))* ?(?:dish(?:ware)?|plate|platter|surface|item|dinnerware(?: item)?)?(?: (?:specifically )?(?:designed|designated|used|meant|intended|reserved)? ?for (?:individual |serving |eating |holding )*(?:meals?|food|dining|servings?|eating))|flat(?: (?:typically|usually|round|circular|ceramic|serving|dining|dinner))* (?:dish(?:ware)?|plate|platter|item|dinnerware(?: item)?)|dish (?:specifically )?(?:designed |designated |used |meant |intended )?for (?:serving |eating |holding )*(?:meals?|food|dining)|dinner plate|platter|saucer|plate",'PLATE'),
 (r"(?:round(?:ed)?|circular|deep|curved|hollow|concaved?)(?: (?:deep|kitchen|ceramic|serving|mixing))* (?:dish|container|vessel|receptacle|bowl)(?: (?:used )?(?:for|to) (?:holding |hold |serving )?food(?: (?:items|servings))?)?|basin|bowl",'BOWL'),
 (r"(?:drinking|beverage|coffee|tea) (?:vessel|receptacle|cup|container|mug)|container for hot beverages|mug|cup",'MUG'),
]
RULES=[(re.compile(r'\b(?:'+p+r')\b'),t)for p,t in RULES]
YELLOW=r"(?:yellow|lemon|sunshine|golden|gold)"
WHITE=r"(?:white|pale|ivory|void of colou?r|without colou?r|colou?rless)"
PACK=dict(SOUP='alphabet soup',BUTTER='butter',CHEESE='cream cheese',PUDDING='chocolate pudding',DRESSING='salad dressing',
          JUICE='orange juice',BBQ='bbq sauce',TOMATO='tomato sauce',KETCHUP='ketchup',MILK='milk')
def atoms(text):
    """List of (atom, start, end, original words). Text is lower case words."""
    s=text;used=[]
    for rx,name in RULES:
        def mark(m):
            used.append((m.start(),m.end(),name,m[0]));return '#'*len(m[0])
        s=rx.sub(mark,s)
    return sorted(used),s
def words(text):return ' '.join(re.findall(r"[a-z]+",text.lower().replace("'",'')))
def canonical(text):
    """Return (command, names) or None."""
    t=words(text)
    found,rest=atoms(t)
    # A trailing request to leave something alone is not part of the goal ("but dont touch the pasta boxes").
    cut=re.search(r'\b(?:but|and|while|ignore|ignoring)?\s*(?:dont|do not|ignore|avoid|without)\b(?! forget)(?! drop)',rest)
    if cut and any(f[0]<cut.start()for f in found):found=[f for f in found if f[0]<cut.start()];rest=rest[:cut.start()]
    if NEG.search(rest):return None
    n=[f[2]for f in found];has=set(n);say=lambda c:(c,n)
    closing=re.search(r'\b(?:clos\w*|shut\w*|secure\w*)\b',rest);opening=re.search(r'\b(?:open\w*|unlock\w*|pull\w* out|slid\w* (?:out|open))\b',rest)
    power=re.search(r'\b(?:turn\w*|switch\w*|activat\w*|power\w*|ignit\w*|light)\b',rest)
    if 'BASKET'in has:
        goods=[]
        for a in n:
            if a in PACK and PACK[a]not in goods:goods.append(PACK[a])
        if has-set(PACK)-{'BASKET'}or not 1<=len(goods)<=2:return None
        # Two things were asked for but only one was recognised, or an unnamed container is left over.
        if len(goods)==1 and re.search(r'\b(?:both|two)\b',rest):return None
        return say('put both the %s and the %s in the basket'%tuple(goods)if len(goods)==2 else 'pick up the %s and place it in the basket'%goods[0])
    if 'MOKA'in has and 'STOVE'in has and not has-{'MOKA','STOVE'}:
        m=[f for f in found if f[2]=='MOKA']
        if re.search(r'\b(?:both|two|each|pair)\b',rest)or(len(m)==1 and m[0][3].endswith('s')and not power):return say('put both moka pots on the stove')
        return say('turn on the stove and put the moka pot on it'if power else 'put the moka pot on the stove')
    if 'BOOK'in has:
        side='back'if re.search(r'\b(?:back|rear|hind)\b',rest)else 'front'if re.search(r'\bfront\b',rest)else None
        if side and(re.search(r'\b(?:caddy|cart|organi[sz]er|holder|trolley)\b',t)):return say('pick up the book and place it in the %s compartment of the caddy'%side)
        return None
    if 'MUG'in has:
        mugs=[f for f in found if f[2]=='MUG'];desc=[]
        spans=[0]+[f[1]for f in found]
        for f in mugs:
            nxt=min([g[0]for g in found if g[0]>=f[1]]+[len(t)]);lo=max([g[1]for g in found if g[1]<=f[0]]+[0])
            around=t[lo:nxt] # words between the neighbouring objects describe this vessel
            y=bool(re.search(YELLOW,around));w=bool(re.search(WHITE,around)or 'palecolored'in around)
            desc.append('yellow and white'if y else 'white'if w else None)
        if 'MICROWAVE'in has and len(mugs)==1:return say('put the yellow and white mug in the microwave and close it')if desc[0]=='yellow and white'and closing else None
        plates=[f for f in found if f[2]in('SIDEPLATE','PLATE')]
        if len(mugs)==2 and len(plates)==2:
            side=[]
            for p in plates:
                m=re.search(r'\b(left|right)',p[3]+' '+t[p[1]:p[1]+34]);side.append(m[1]if m else None)
            if set(side)=={'left','right'}and set(desc)=={'white','yellow and white'}and mugs[0][0]<plates[0][0]<mugs[1][0]<plates[1][0]:
                return say(f'put the {desc[0]} mug on the {side[0]} plate and put the {desc[1]} mug on the {side[1]} plate')
            return None
        if len(mugs)==1 and 'PUDDING'in has and plates and desc[0]:
            i=[f for f in found if f[2]=='PUDDING'][-1];m=re.search(r'\b(left|right)\b',t[i[1]:])
            return say(f'put the {desc[0]} mug on the plate and put the chocolate pudding to the {m[1]} of the plate')if m else None
        return None
    if 'WINE'in has:
        for a,c in(('RACK','rack'),('CABINET','top of the cabinet')):
            if a in has:return say('put the wine bottle on %s%s'%('the 'if a=='RACK'else '',c))
        return None
    if 'CHEESE'in has and has&{'BOWL','DARKBOWL'}and not has-{'CHEESE','BOWL','DARKBOWL'}:return say('put the cream cheese in the bowl')
    drawer=next((d for d in('DRAWERTOP','DRAWERMID','DRAWERLOW')if d in has),None)
    level=dict(DRAWERTOP='top',DRAWERMID='middle',DRAWERLOW='bottom').get(drawer)
    # An unqualified "dish" is a bowl only when it is the thing being put away and nothing else can be moved.
    plain=re.search(r'\bdish\b',rest)
    vessel=has&{'BOWL','DARKBOWL'}
    order=[f[2]for f in found]
    if drawer and 'PLATE'not in has and not(plain and vessel):
        if vessel or plain:
            if closing and level=='bottom':return say('put the black bowl in the bottom drawer of the cabinet and close it')
            if level=='top'and not closing:return say('open the top drawer and put the bowl inside')
            return None
        if opening and not closing:return say(f'open the {level} drawer of the cabinet')
        if closing and not opening:return say(f'close the {level} drawer of the cabinet')
        return None
    if 'PLATE'in has and 'STOVE'in has and not vessel and re.search(r'\b(?:front|toward|towards|before)\b',rest):return say('push the plate to the front of the stove')
    if vessel or(re.search(r'\b(?:dish|vessel|container|receptacle)\b',rest)and 'CABINET'in has):
        plates=[f for f in found if f[2]=='PLATE'];bare=[m for m in re.finditer(r'\bdish\b',rest)]
        if plates or(bare and vessel and 'DARKBOWL'in has):
            v=next((f for f in found if f[2]in('DARKBOWL','BOWL')),None)
            if v is None:return None
            ends=[f[0]for f in plates]+[m.start()for m in bare if m.start()>v[1]]
            if not ends or max(ends)<v[1]:return None
            goal=max(ends)
            # The words between the vessel and its destination say where it is now.
            src=[f for f in found if v[1]<=f[0]<goal and f is not v];gap=rest[v[1]:goal]
            near=re.search(r'\b(?:next to|beside|adjacent|alongside|near|close to|by)\b',gap)
            names={f[2]for f in src}
            plate_mentions=len([e for e in ends if e<goal])
            between=re.search(r'\bbetween\b',gap)
            if between and 'RAMEKIN'in names:rel='between the plate and the ramekin'
            elif re.search(r'\b(?:middle|cent(?:er|re))\b',gap):rel='from table center'
            elif 'DRAWERTOP'in names:rel='in the top drawer of the wooden cabinet'
            elif 'RAMEKIN'in names:rel=('next to'if near else 'on')+' the ramekin'
            elif 'COOKIE'in names:rel=('next to'if near else 'on')+' the cookie box'
            elif 'STOVE'in names:rel='on the stove'
            elif 'CABINET'in names:rel='on the wooden cabinet'
            elif near and plate_mentions:rel='next to the plate'
            elif not names and not plate_mentions and 'BOWL'in has and 'DARKBOWL'not in has and not near:return say('put the bowl on the plate')
            else:return None
            return say(f'pick up the black bowl {rel} and place it on the plate')
        if 'STOVE'in has and not has-{'BOWL','DARKBOWL','STOVE'}:return say('put the bowl on the stove')
        if re.search(r'\bdrawer\b',rest):return None
        if 'CABINET'in has and not has-{'BOWL','DARKBOWL','CABINET'}:return say('put the bowl on top of the cabinet')
        return None
    if n and set(n)=={'STOVE'}and power:return say('turn off the stove'if re.search(r'\b(?:off|deactivat\w*)\b',rest)else 'turn on the stove')
    return None
