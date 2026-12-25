"""casa_v5/kettle sealed package cwke7: every file of its part folder kettle_f6bdfbc1 byte for byte (files.sha256 of the original: f6bdfbc1...).
This wrapper (casa_v7/final, 24 Dec) accepts only the two sentence kinds the kettle key measured on new starts in batch ked3:
'boil' (kettle from the counter to a burner, then burner on: 8 of 14) and 'tip' (dump the pan onto the plate, pan back to the stove: 8 of 14).
The folder's own part.py would also take a lone kettle carry and "pan into the sink"; those were never measured in a batch and are refused here."""
import part,tip,vessel
def accepts(text):
    if part.kettle(text)=='boil':return'boil'
    if tip.kind(text)=='tip'and len(vessel.steps(text))==2:return'tip'     # exactly the two steps; a sentence that asks for more is refused
    return None
def run(text,first,send,grab,budget,judge=None):
    if not accepts(text):return dict(reason='unsupported instruction')
    return part.run(text,first,send,grab,budget,judge=judge)
