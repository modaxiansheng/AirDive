"""Route standalone instructions to a single fixed, feedback-based kitchen actor."""
import re
from importlib import import_module

def select(text):
    if type(text) is not str:return None
    s=' '.join(text.casefold().strip(' .!').split())
    if re.fullmatch('close (the )?(refrigerator|fridge)( doors?)?',s):return 'refrigerator'
    if re.fullmatch(r'pick the (wine|bottle) from the counter and place it in the cabinet',s):return 'shelf'
    s=s.replace('manuever','maneuver')
    return {'open the cabinet door':'cabinet',
            'turn on the sink and maneuver the spout to wash all locations of the sink basin':'rinse',
            'fully slide the top dishwasher rack in':'rack',
            'fully slide the top dishwasher rack out':'rack',
            'close the toaster oven door':'oven',
            'press the start button on the microwave':'microwave',
            'turn on the sink faucet':'faucet',
            'open the cabinet doors':'cabinet',
            'open the stand mixer head':'mixer'}.get(s)

def run(instruction,v,send,grab,budget):
    label=select(instruction)
    if not label:return dict(reason='unhandled instruction')
    actor=import_module('operate_'+label)
    result=actor.run(instruction,v,send,grab,budget)
    return dict(result,routed_skill=label)
