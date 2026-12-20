"""Recompute input overlap and scope from anonymous aggregate counts."""
import argparse,csv,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def require(test,what):
    if not test:raise ValueError(what)
def read(name,expected):
    blob=(HERE/(name+'.csv')).read_bytes().replace(b'\r\n',b'\n')
    require(hashlib.sha256(blob).hexdigest()==expected,'Data mismatch in '+name)
    return list(csv.DictReader(blob.decode('ascii').splitlines()))

def report(tex=None):
    grouped=read('records','e518d6eed4534f621975b91d674076fac54f288713d2528c8593d3f11ace8148')
    configs=read('configurations','da5e14903ce9fabda246bf046de9563a3f5188c3c880ffeabfe77fbb484e3499')
    panel=read('panel','5efb887b1788f7820cd929b6747122a09e70e883ad873a45c8279d40a3b6b94c')
    sets={};checks={}
    for x in grouped:
        n=int(x['entries'])
        a,b,c,d,e=[int(x[k]) for k in ('initial','expanded','trace_only','recent','other_seed')]
        require(n>0 and a<=b and c<=b and set((a,b,c,d,e))<={0,1},'boolean fields')
        for key,include in [('initial',a),('expanded',b),('recent',d),('recent_extra',d and not a),
          ('other_seed',e),('both',e and (b or d)),('inventory_delta',b and not a),('delta_also_recent',b and not a and d),
          ('digest_or_receipt',d or (b and not c)),('trace_only',b and c and not d)]:
            if include:checks[key]=checks.get(key,0)+n
        code='exact' if b or d else 'cross_seed_only' if e else 'no_match'
        if x['stratum'] not in sets:sets[x['stratum']]=dict(exact=0,cross_seed_only=0,no_match=0)
        sets[x['stratum']][code]+=n
    matches={k:sum(v[k]for v in sets.values())for k in ('exact','cross_seed_only','no_match')}
    require(sum(matches.values())==6300 and checks['other_seed']-checks['both']==matches['cross_seed_only'],'disjoint groups')
    extra=checks['inventory_delta']-checks['delta_also_recent']
    require(sets['unmatched']['exact']==extra and sum(sets['unmatched'].values())==2246,'earlier stratum')
    require(checks['initial']+checks['recent_extra']+extra==matches['exact'],'union')
    require(checks['digest_or_receipt']+checks['trace_only']==matches['exact'],'source type')
    exact=cross=none=empty=n_configs=0
    for x in configs:
        m,z,a,b,c,n=[int(x[k])for k in ('indices_per_configuration','zero','one','two','three','configurations')]
        require(m in (25,50) and z+a+b+c==m and n>0,'group size')
        n_configs+=n
        # One matched seed leaves two other seeds, two matches leave one.
        exact+=n*(a+2*b+3*c);cross+=n*(2*a+b);none+=n*3*z
        if c==m:empty+=n
    require(n_configs==54 and (exact,cross,none)==tuple(matches.values()),'configuration cross-check')
    require((exact,cross,none,empty)==(4214,304,1782,9),'overlap counts')
    p={k:sum(int(x[k])for x in panel)for k in ('initial','expanded','inputs')}
    require(p==dict(initial=42,expanded=43,inputs=54),'development overlap')
    require([int(panel[0][k])for k in ('initial','expanded','inputs')]==[29,29,40],'early subgroup')
    answer=dict(roster=matches,initial_groups=sets,sources=checks,fully_covered_by_exact_matches=empty,development_panel=p)
    if tex:
        s=' '.join(tex.read_text(encoding='utf-8').split())
        for phrase in (f"earlier records for at least {p['expanded']}",f"matched {checks['initial']:,} entries, including {p['initial']} of the {p['inputs']} panel inputs",
          "43rd panel input. Both audits matched 29 of the first 40 inputs",
          f"at least {exact:,} of 6,300 entries. Of the remainder, {cross} matched a configuration and layout index under a different seed",
          f"The other {none:,} lacked either match",f"Removing only the {exact:,} exact matches would leave nine configurations without any entries",
          f"development receipts added {checks['recent_extra']} entries",
          f"A wider search added {extra} more from {sum(sets['unmatched'].values()):,} originally unmatched entries",
          f"For {checks['digest_or_receipt']:,} matches we had a result digest or a local receipt. For {checks['trace_only']} we relied",
          "Full evaluation requires 6,300 new verdicts"):
            require(phrase in s,'Source mismatch for '+phrase)
        answer['verified']='Section 5.1 and Appendices C and E'
    return answer
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--tex',type=Path)
    print(json.dumps(report(cli.parse_args().tex),indent=2))
