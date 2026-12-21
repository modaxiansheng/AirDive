"""Pre-action route decisions in metres, no scene metadata."""
def start(mode,count,err):
    if mode in ('height','wait','refit','add'):return mode
    if mode=='B0':return 'add' if count==0 else start('B',count,err)
    assert mode in ('A','B') and count>=0
    if count==0:return 'height'
    if mode=='A':return 'refit' if count==1 and err>.012 else 'height'
    return 'height' if err<=.015 else ('refit' if err<=.0675 else 'add')
def escalate(mode,first,inserted):
    return mode=='A' and first=='refit' and not inserted
if __name__=='__main__':
    from math import nextafter,inf
    for count in (0,1,2,3):
        for v in (.0,.012,nextafter(.012,inf),.015,nextafter(.015,inf),.0675,nextafter(.0675,inf)):
            arg=v if count else None
            assert (start('A',count,arg)=='refit')==(count==1 and v>.012)
            b=start('B',count,arg)
            assert (b=='add')==(count>0 and v>.0675)
            assert (b=='refit')==(count>0 and .015<v<=.0675)
    for mode in ('height','wait','A','B','refit','add'):
        for path in ('height','wait','refit','add'):
            for yes in (True,False):
                assert escalate(mode,path,yes)==((mode,path,yes)==('A','refit',False))
    print('threshold and escalation checks passed')
