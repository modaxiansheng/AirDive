"""Single entry point with the suite7 worker calling convention: run(text, frame, send, grab, budget).
send(cmd, stage) -> (done, state); grab(name, camera='left'|'right'|'wrist') -> RGB-D frame,
as made by cams.grabber. A host without right and wrist depth is refused with zero steps.
judge(image, nouns) -> scores comes from names.Local. Without it the name check is recorded as not done.
accepts(text) is true only for instructions whose source and destination this skill implements."""
from words import parse
SOURCES={'plate','sink','drawer','toaster'};DESTINATIONS={'plate','bowl','pan','counter'}
def accepts(text):
    leg=parse(text);return bool(leg)and leg['source']in SOURCES and leg['destination']in DESTINATIONS
def run(text,frame,send,grab,budget,ground=None,judge=None):
    if not accepts(text):return dict(leg=parse(text),log=[],tries=[],stage='parse',reason='unsupported instruction',steps=0)
    import skill,again
    return again.run(lambda t,v,s,g,b:skill.run(t,v,s,g,b,ground,judge),text,frame,send,grab,budget,least=120)
