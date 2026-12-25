"""casa_v9/final: the shelf part of cwcx5 byte for byte; this wrapper lets in only sentences that take something OUT of a cabinet and put everything on the cutting board
(BreadSelection, the only shelf task that was compared in cxf/cxfv). Everything else stays with the shelf part of cp543m6f."""
import part,caps
def accepts(text):
    return part.accepts(text)and all(s['do']=='move'and s['dst']=='cutting board'for s in caps.route(text)['steps'])
def run(text,first,send,grab,budget,judge=None):
    if not accepts(text):return dict(reason='unsupported instruction')
    return part.run(text,first,send,grab,budget,judge=judge)
