import json,sys
for t in sys.argv[1:]:
    try: d=json.load(open(f'../scratch/arena/{t}.json'))
    except Exception: print(t,'missing'); continue
    for s in d['runs']:
        r=d['runs'][s][0]; p=r['first_prompt']
        print(t.ljust(12),s.ljust(8),'submit->sampler',round(p['submit_to_sampler_s'],2),'first-step',round(p['sampler_start_to_first_step_s'],2),'first prompt',round(p['total_s'],1),'second',round(r['second_prompt']['total_s'],1))
