"""casa_v8/atomic: two fixtures by measured geometry. Drawer under the counter (named side) pulled open; lowered toaster-oven door closed."""
def accepts(text):
    import drawer,oven
    if drawer.side(text):return 'drawer'
    if oven.accepts(text):return 'oven'
def run(text,first,send,grab,budget,judge=None):
    import drawer,oven,again
    k=accepts(text)
    if not k:return dict(reason='unsupported instruction')
    return again.run((drawer if k=='drawer'else oven).run,text,first,send,grab,budget)
