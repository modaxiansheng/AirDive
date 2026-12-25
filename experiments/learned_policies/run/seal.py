"""python seal.py LIST DATA [RULES] : freezes list and code, once, before the first counted episode. Every worker compares both hashes at its start."""
import sys,time;from pathlib import Path;import common,make_list
L,D=Path(sys.argv[1]),Path(sys.argv[2]);R=make_list.build();make_list.check(R);assert make_list.same(R,L),'the list is not the one of make_list.py'
assert not (D/'SMOKE').exists() and not list(D.glob('out/*')) and not list(D.glob('claims/*'));D.mkdir(parents=True,exist_ok=True)
common.put(D/'SEALED.json',dict(code=common.CODE,list=common.digest(L),rules=common.digest(sys.argv[3]) if len(sys.argv)>3 else '',episodes=len(R),time=time.strftime('%F %T%z')));print((D/'SEALED.json').read_text())
