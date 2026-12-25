"""casa_compose version w2 as in batch cp543w2 (washing under the tap, cutting station, choice of a cutting tool). No language model, as measured.
accepts() is the rule of compose.accepts without importing the whole skill; tests/test_routes.py compares the two."""
def accepts(text):
    import caps
    r=caps.route(text)
    if r['level']not in('have','here'):return False
    def can(s):
        if s['do']=='set':return(s['what'],s['state'])==('faucet','on')
        if s['do']=='act':return s['verb']=='wait for'
        return s['dst']in('plate','bowl','pan','counter','cutting board','sink','under spout')and s['src']in(None,'counter','plate','sink','drawer','toaster')
    return all(can(s)for s in r['steps'])
def run(text,first,send,grab,budget):
    import compose
    return compose.run(text,first,send,grab,budget)
