"""Instruction text selects one skill. Nothing else enters the choice."""
def norm(t):return ' '.join(t.casefold().strip(' .!').replace('manuever','maneuver').split())
OLD={'close the toaster oven door':'operate_oven','fully slide the top dishwasher rack in':'operate_rack','fully slide the top dishwasher rack out':'operate_rack',
     'turn on the sink and maneuver the spout to wash all locations of the sink basin':'operate_rinse',
     'open the stand mixer head':'operate_mixer','open the cabinet doors':'operate_cabinet','open the cabinet door':'operate_cabinet'}
def route(text):
    import kettle
    return 'kettle'if kettle.accepts(text)else OLD.get(norm(text))
def run(text,v,send,grab,budget):
    import kettle
    if kettle.accepts(text):return kettle.run(text,v,send,grab,budget)
    m=OLD.get(norm(text))
    if m is None:return dict(reason='unsupported instruction')
    if m=='operate_rack'and norm(text).endswith(' in'):
        import slide_in,load
        L=load.Load(send,v);out=slide_in.run(v,L,grab,budget);out['load']=L.log;return out
    import importlib,load
    L=load.Load(send,v);out=importlib.import_module(m).run(text,v,L,lambda name:grab(name,camera='right'if name.startswith('right')and m in('operate_rinse','operate_rack')else'left'),budget);out['load']=L.log;return out
