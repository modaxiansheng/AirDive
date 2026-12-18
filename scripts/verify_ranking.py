"""Validate aggregate-only presentation data, without raw run folders."""
import json, math, sys, copy
from pathlib import Path
if not __debug__: raise RuntimeError('Run without -O')
ARMS=('live','barrier','fixed','rule','no_prefix','pose')
ARCHIVE={
 'coverage':([4,4,4,4,4,4],[4,4,4,4,4,1],5,5,12,[(-71.69,5,-71.69,5),(-33.65,4,-33.65,4)]),
 'ranking':([1]*6,[2]*6,11,6,11,[(-71.64,5,-9.96,2),(-31.78,4,2.40,3)])}
def validate(d):
    assert set(d)=={'schema','study','additional_benchmark_starts','selection','overlap','design','panels'}
    assert d['schema']==1 and d['additional_benchmark_starts']==0
    assert set(d['panels'])==set(ARCHIVE)
    assert d['selection']=={k:dict(roster=n,previously_ranked=m,selected=6) for k,n,m in [('base',1800,48),('pro',7200,768)]}
    for k,counts in [('jobs',(12,12,0,0)),('input',(12,12,0,0)),('vision',(12,12,0,0)),('state',(12,12,0,0)),
                     ('tasks',(12,9,2,4)),('instructions',(11,8,3,5))]:
        assert d['overlap'][k]==dict(zip(('coverage_unique','ranking_unique','shared_unique','ranking_reused'),counts))
    for name,(ba,pr,ranked,changed,same,expected) in ARCHIVE.items():
        p=d['panels'][name]
        assert set(p)=={'label','base','pro','combined'}
        for i,suite in enumerate(('base','pro','combined')):
            s=p[suite]
            n=12 if i==2 else 6
            assert s['starts']==n and s['trials']==6*n
            assert set(s['arms'])==set(ARMS) and set(s['versus'])==set(ARMS[1:])
            for section in ('arms','versus'):
                for arm,stats in s[section].items():
                    for key,v in stats.items():
                        if key=='warm':
                            assert i<2 and set(v)=={'full_s','task_progress_ms','first_motion_ms'}
                            for t in v.values():
                                assert set(t)=={'pairs','median'} and type(t['pairs'])==int and 0<=t['pairs']<=5
                                assert (t['median'] is None if t['pairs']==0 else math.isfinite(t['median']))
                            assert v['full_s']['pairs']==5
                        else:
                            assert type(v)==int and 0<=v<=n
                            if i==2:assert v==sum(p[q][section][arm][key] for q in ('base','pro'))
                    if section=='arms':
                        assert stats['requests']==(0 if arm=='rule' else n)
                        assert stats['ranked']<=stats['requests']
                        if i<2:assert stats['successes']==[ba,pr][i][ARMS.index(arm)]
                    else:
                        assert stats['gained']-stats['lost']==s['arms']['live']['successes']-s['arms'][arm]['successes']
                        if name=='ranking' or arm=='fixed':assert stats['gained']==stats['lost']==0
            if i<2:
                m=s['versus']['barrier']['warm']
                assert tuple(q for k in ('first_motion_ms','task_progress_ms') for q in (round(m[k]['median'],2),m[k]['pairs']))==expected[i]
        a=p['combined']['arms']['live']
        t=p['combined']['versus']['fixed']
        assert a['ranked']==t['changed_order']==t['changed_attempts']==ranked
        assert t['changed_first']==changed and t['changed_selection']==0
        assert t['same_commands']==t['same_feedback']==same
        assert a['no_progress']==a['exhausted_skills']==(6 if name=='ranking' else 1)
        assert a['failures_after_progress']==3
    import re
    assert not re.search(r'([0-9a-f]{16,}|[\\/]|"uid"|"seed"|"episode"|"index"|"rows")',json.dumps(d))
def negative(d):
    for keys,val in [
        (('additional_benchmark_starts',),12),
        (('overlap','jobs','shared_unique'),1),
        (('panels','ranking','combined','versus','fixed','gained'),1),
        (('panels','ranking','base','versus','barrier','warm','task_progress_ms','pairs'),5),
        (('panels','ranking','base','versus','barrier','warm','first_motion_ms','median'),71.64),
        (('panels','coverage','label'),'uid='+'0'*16)]:
        x=copy.deepcopy(d)
        o=x
        for k in keys[:-1]:o=o[k]
        o[keys[-1]]=val
        try: validate(x)
        except AssertionError: continue
        raise RuntimeError('Uncaught alteration')
if __name__=='__main__':
    f=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1] / 'results' / 'paired-ranking.json'
    data=json.loads(f.read_text())
    validate(data)
    negative(data)
    print('Verified two separate development panels, six controls, matched counts and timing, six negative tests.')
