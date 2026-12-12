import json,sys
for t in sys.argv[1:]:
    try: d=json.load(open(f'../scratch/arena/{t}.json'))
    except Exception: print(t,'missing'); continue
    rs=d['runs']['runtime']
    g=lambda pr: [round(next(e['seconds'] for e in r[pr]['node_s'] if e['node']=='decode'),2) for r in rs]
    print(t.ljust(18),'first prompt',[round(r['first_prompt']['total_s'],1) for r in rs],'second',[round(r['second_prompt']['total_s'],1) for r in rs],'decode',g('first_prompt'),g('second_prompt'),'2nd first-step',[round(r['second_prompt']['sampler_start_to_first_step_s'],2) for r in rs],'unevictable',round(d['summary']['runtime']['peak_host_unevictable_gib'],1))
