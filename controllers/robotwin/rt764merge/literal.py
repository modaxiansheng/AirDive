"""Prefer the original instruction when both visual referring expressions are intact."""
import re
from airdive.language import roles
from airdive.planner import PlanningError
from binding556 import requests as fallback

def requests(text,recipe):
    if recipe.op=='place'and recipe.items==('bottle',) and recipe.target=='pad':
        action,items=roles(text)
        if action=='pick'and len(items)==2 and items[1]in ('pad','the pad'):
            src=items[0]
            if (src.count('bottle')==1 and re.fullmatch(r'[a-z]+(?:[- ][a-z]+)*',src)
                and not re.search(r'(?:^| )(?:arm|hand|grab|place|put|position|using|transfer|move|left|right|or|both|other)(?: |$)',src)):
                return (text,)
    result=fallback(text,recipe)
    if any(re.search(r'-(?:\s|$)',q) for q in result):
        raise PlanningError('incomplete entity modifier')
    return result
