"""Compare the two fresh period runs to every original arm and their recorded wall times."""
import json
import statistics
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASE = HERE / 'short-b2'
REVERSE = HERE / 'short-b2-reverse'


def table(directory, name):
    rows = [json.loads(s) for s in (directory/name/'requests.jsonl').read_text().splitlines()]
    assert len(rows) == 100 and sum(len(r['output_ids']) for r in rows) == 3200
    return rows


def compare(a,b):
    diffs = []
    same = 0
    for x,y in zip(a,b,strict=True):
        assert all(x[k]==y[k] for k in ('rid','agent','round','stage','prompt_sha256','prompt_tokens','finish_reason'))
        same += sum(t==u for t,u in zip(x['output_ids'], y['output_ids'],strict=True))
        if x['output_ids'] != y['output_ids']:
            diffs.append(x['rid'])
    return dict(exact=100-len(diffs),requests=100,same_positions=same,positions=3200,mismatches=diffs)


def main():
    first = json.loads((BASE/'report.json').read_text())
    second = json.loads((REVERSE/'report.json').read_text())
    assert first['settings']==second['settings']
    prior = {name:table(BASE,name) for name in first['arms']}
    again = {name:table(REVERSE,name) for name in second['arms']}
    cross = {a+'_reverse_vs_'+b:compare(ta,tb) for a,ta in again.items() for b,tb in prior.items()}
    elapsed = {a:[source['arms'][a]['series_s'] for source in (first,second)] for a in again}
    pairs = [k/h for k,h in zip(elapsed['kvflow-period'],elapsed['hmm-period'])]
    median_ratio = statistics.median(elapsed['kvflow-period']) / statistics.median(elapsed['hmm-period'])
    out=dict(orders=[['kvflow-period','hmm-period'],['hmm-period','kvflow-period']],
             original_intervening_arms=['hmm','kvflow-verify','hmm-reference','kvflow-reference'],
             elapsed_s=elapsed,paired_hmm_over_kvflow=pairs,median_elapsed_ratio=median_ratio,
             complete_runs_per_period_policy=2,complete_runs_for_each_other_policy=1,cross_cohort=cross,
             reverse_within=second['pairwise'],initial_pair_count=len(first['pairwise']),
             all_unique_pairs=len(cross)+len(first['pairwise'])+len(second['pairwise']))
    (REVERSE/'cross-cohort.json').write_text(json.dumps(out,indent=2)+'\n')
    print(elapsed,pairs,median_ratio,out['all_unique_pairs'],min(r['same_positions'] for r in cross.values()))


if __name__=='__main__':
    main()
