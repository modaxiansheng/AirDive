"""Router for two simulation-only research controls. No automatic execution."""
import re
import drawer42 as drawer, operate_stove as stove

def branch(text):
    if not isinstance(text,str)or len(text)>180:return
    if re.fullmatch(r'turn off the (front|back) (left|right) burner of the stove',text.strip(' .').lower()):
        return 'stove'
    if re.fullmatch(r'open the (left|right|middle|center) drawer',' '.join(text.lower().strip(' .').split())):
        return 'drawer'

def matches(text):
    return branch(text) is not None

def run(text,f,send,grab,budget):
    """Direct contract of the simulation host. Caller must check reset and resource guards."""
    name=branch(text)
    if name is None:return dict(end='unmatched',used=0,stages=[])
    if type(budget)is not int or not 650<=budget<=750:
        return dict(end='budget',used=0,stages=[])
    controller=drawer if name=='drawer'else stove
    return controller.run(text,f,send,grab,budget)
