"""Alternating control/time-budget measurements for the display-only trial."""
import hashlib
import statistics
import smoothing_trial as t


def main():
    base=t.SOURCE;rows=[];expected=None
    for rep in range(3):
        modes=['budget_original','budget500','budget1000']
        if rep%2:
            modes.reverse()
        for mode in modes:
            t.SOURCE=base if mode=='budget_original' else t.RUN/('candidate_budget_%sus.json'%mode[6:])
            row,prefix=t.measure(mode,rep)
            if expected is None:
                expected=prefix
            row['pre_first_snapshots_identical']=prefix==expected
            row['first_and_final_cost_identical']=(row['first_cost']==.8052485298165992
                and row['cost_at_02']==.7861925526841194)
            rows.append(row)
            t.save(t.RUN/'budget_comparison.json',dict(results=rows,
                binary_sha256=hashlib.sha256((t.BUILD/'bin/visualization_compatibility_check').read_bytes()).hexdigest()))
    summary={}
    for mode in ['budget_original','budget500','budget1000']:
        profile_b=[r for r in rows if r['mode']==mode]
        summary[mode]={k:statistics.median(r[k] for r in profile_b) for k in [
            'first_time','post_first_frames','visible_state_changes','max_post_first_change_gap_ms','cost_at_02']}
        summary[mode]['pre_first_snapshots_identical']=all(r['pre_first_snapshots_identical'] for r in profile_b)
        summary[mode]['first_and_final_cost_identical']=all(r['first_and_final_cost_identical'] for r in profile_b)
        print('BUDGET_SUMMARY',mode,summary[mode],flush=True)
    t.save(t.RUN/'budget_summary.json',summary)


if __name__=='__main__':
    main()
