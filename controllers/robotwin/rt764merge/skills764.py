"""One list of all skills that a sentence alone selects. One dispatcher, one record form (contact5.session), one receipt rule.

    name in fixes.json : (module that has select(text) and rollout(...), files whose digests the record carries)
The first skill of the list that selects a sentence gets it. The offline check (check/routes.py) shows that no stored sentence is selected twice;
should a new one be, the others are written into the record as rivals. lid and pour of the fix "contact" come before everything here.
A sentence that nothing selects reaches the program below with untouched arguments. A selected one never does: a refusal ends the start."""
import importlib
SKILLS=dict(strike='strike6',fan='face6',mug='hang6',sign='turn6',scan='scan6',drawer='drawer',bins='bottles',canpot='canpot',shoes='shoes6',basket='basket6')
FILES=dict(strike=('strike6','face6','tools6'),fan=('face6','tools6'),mug=('hang6','face6','tools6'),sign=('turn6',),scan=('scan6',),drawer=('drawer','hinge6'),
    bins=('bottles','drawer','hinge6'),canpot=('canpot','seen6','lift6'),shoes=('shoes6','seen6'),basket=('basket6','seen6','canpot','lift6'))
CALLS=2                                      # model calls that the receipt rule allows such a start
_on=[()]
def claims(text,on=None):
    return[n for n in(_on[0]if on is None else on)if importlib.import_module(SKILLS[n]).select(text)]
def fix_of(module):return next((n for n,m in SKILLS.items()if m==module),'contact')
def install(entry,on):
    """on: names in the order of SKILLS. Loads the arm model and every module before any image exists."""
    import contact5
    _on[0]=tuple(n for n in SKILLS if n in on);contact5.robot()
    for n in _on[0]:importlib.import_module(SKILLS[n])
    ask,base=contact5.ask,entry.rollout
    def limited(planner,obs,query,plans,tracked,env):
        """The skills already treat a missing answer as no answer. A question too many would void the receipt and halt the run."""
        return ask(planner,obs,query,plans,tracked,env)if len(plans)<CALLS else None
    def rollout(env,obs,planner,mode='stream',max_plans=2,save_frame=None):
        import lid,pour
        text=obs.instruction;c=[]if lid.select(text)or pour.select(text)else claims(text)
        if not c:return base(env,obs,planner,mode,max_plans,save_frame)
        out=importlib.import_module(SKILLS[c[0]]).rollout(env,obs,planner,mode,max_plans,save_frame)
        if c[1:]:out['contact5']['rivals']=c[1:]
        return out
    contact5.ask,entry.rollout=limited,rollout
