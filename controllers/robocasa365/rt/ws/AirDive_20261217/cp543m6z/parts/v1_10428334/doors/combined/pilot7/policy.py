"""Instruction-only dispatch over a single immutable library of native-control skills."""
import control_core

def select(text):
    base=control_core.select(text)
    if base:return base
    from control_pair import branch
    return branch(text)

def run(instruction,v,send,grab,budget):
    label=select(instruction)
    if not label:return dict(reason='unhandled instruction')
    if label in ('drawer','stove'):
        from control_pair import run as invoke
        result=invoke(instruction,v,send,grab,budget)
        return dict(result,routed_skill=label,reason=result.get('end'))
    return control_core.run(instruction,v,send,grab,budget)
