"""casa_v4/devices frozen version: every controller file of the sealed batch cp543dvf (seal ee72ec9a, program a6ddc797), byte for byte.
Accepted here are only the three skills the review of 24 Dec took over: electric kettle lever, cabinet doors, top dishwasher rack 'in'.
Sink rinsing, rack 'out', toaster oven door and stand mixer head are refused by this wrapper and stay with version 1, although the folder's own
skill.py would take them (rinsing and mixer were never run in this version, oven 0 of 5, rack 'out' 0 of 3). Their files stay so that the folder equals the measured program."""
KETTLE=('press down the lever to turn on the electric kettle','turn on the electric kettle','press the lever to turn on the electric kettle')     # kettle.accepts
OTHER={'open the cabinet doors':'cabinet','open the cabinet door':'cabinet','fully slide the top dishwasher rack in':'rack_in'}                # three of the seven rows of skill.OLD
def accepts(text):
    if ' '.join(text.lower().strip(' .').split())in KETTLE:return 'kettle'
    return OTHER.get(' '.join(text.casefold().strip(' .!').replace('manuever','maneuver').split()))     # skill.norm
def run(text,first,send,grab,budget):
    if not accepts(text):return dict(reason='unsupported instruction')
    import skill
    return skill.run(text,first,send,grab,budget)
