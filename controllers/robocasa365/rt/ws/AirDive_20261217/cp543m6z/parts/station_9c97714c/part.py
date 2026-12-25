"""Steps of a sentence on the grasp skill pick M: washing under the tap, cutting station, choice of a cutting tool, and a pan and a sponge into the sink with the water on.
The rule of the older compose part, plus one more step: a pan from the counter into the sink (the vessel skill of casa_v5/kettle)."""
def pan(s):return s['do']=='move'and s['item']=='pan'and s['dst']=='sink'and s['src']in(None,'counter')
def accepts(text):
    import caps
    r=caps.route(text)
    def can(s):
        if pan(s):return True
        if s['do']=='set':return(s['what'],s['state'])==('faucet','on')
        if s['do']=='act':return s['verb']=='wait for'
        return caps.need(s)[0]in('have','here')and s['dst']in('plate','bowl','pan','counter','cutting board','sink','under spout')and s['src']in(None,'counter','plate','sink','drawer','toaster')
    if not any(pan(s)or s.get('dst')=='cutting board'for s in r['steps'])or any(s.get('dst')=='under spout'for s in r['steps']):return False      # washing stays with the older part
    rest=[n for n in r['needs']if n!='grasp and carry a pan, kettle, bowl, basket, tray or colander']
    return bool(r['steps'])and not r.get('unparsed')and not rest and all(can(s)for s in r['steps'])and(r['level']in('have','here')or any(map(pan,r['steps'])))
def run(text,first,send,grab,budget,judge=None):
    import compose
    return compose.run(text,first,send,grab,budget,judge=judge)
