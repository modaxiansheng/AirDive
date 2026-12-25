"""Shelf part (casa_v6/cabinet): from the counter onto a cabinet shelf, next to a counterpart in a cabinet, and out of a cabinet onto a board, plate or counter.
Accepted only when at least one step goes into or out of an open cabinet and every other step is a plain pick the same skill owns.
The freezer stays refused (no simulated win). Sentences without any cabinet stay with the other parts."""
def accepts(text):
    import caps
    r=caps.route(text)
    if r['level']not in('have','here'):return False
    def shelf(s):return s['do']=='move' and(s['src']=='cabinet'or(s['dst']or'').split()[-1]=='cabinet')
    def plain(s):
        if s['do']=='set':return(s['what'],s['state'])==('faucet','on')
        if s['do']=='act':return s['verb']=='wait for'
        return s['dst']in('plate','bowl','pan','counter','cutting board','sink','under spout')and s['src']in(None,'counter','plate','sink','drawer','toaster')
    return any(map(shelf,r['steps'])) and all(shelf(s)or plain(s)for s in r['steps'])
def run(text,first,send,grab,budget,judge=None):
    import compose
    return compose.run(text,first,send,grab,budget,judge=judge)
