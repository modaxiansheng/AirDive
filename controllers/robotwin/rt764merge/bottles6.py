"""Two bottles, one per hand: relay.bottles() takes the round body nearest to each hand, also a can. Here a bottle must be slender.

The first answer is kept whenever both of its bodies are slender. Otherwise the two slender round bodies are taken, if there are exactly two and
one stands clearly left of the other. Heights cut by the picture edge only make a body look less slender, never more."""
import numpy as np
SLENDER=2.3                                     # height over width: drink cans are 1.7 to 2.1, bottles above 2.6 even with the cap out of view
NOTES=[]
def install():
    import relay
    if getattr(relay,'slender',False):return
    old=relay.bottles
    def bottles(obs):
        found=why=None
        try:found=old(obs)
        except relay.PlanningError as e:why=e
        thin=lambda b:b.round and b.height>SLENDER*max(b.size)
        if found and all(thin(b)for b in found.values()):return found
        tall=sorted((b for b in relay.geo.bodies(obs,top=.32)if b.height>.10 and .036<b.size[0]<relay.geo.WIDE and thin(b)),key=lambda b:b.xy[0])
        if len(tall)==2 and tall[1].xy[0]-tall[0].xy[0]>.10 and tall[0].xy[0]<.05 and tall[1].xy[0]>-.05:
            NOTES.append(str(why)if why else'a chosen body was no bottle');return dict(left=tall[0],right=tall[1])
        if why:raise why
        return found
    relay.bottles=bottles;relay.slender=True
