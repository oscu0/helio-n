#!/usr/bin/env python3
"""Freeze 2024–2025 inputs and summarize paired tracked forecasts by UTC year."""

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from SDO_Hourly_Manifest import AIA_NAME,HMI_NAME
from Filament_HMI_Paired import SATELLITES, b1_fill, classify_events, score_hss_events, speed_events

START,END = pd.Timestamp('2024-01-01'),pd.Timestamp('2026-01-01')
JUNE,JULY = pd.Timestamp('2024-06-01'),pd.Timestamp('2024-07-01')
ARCHIVE = ROOT/'Outputs/SW/Archive'
OBSERVATIONS = ROOT/'Data/CDAWeb Validation/merged'


def freeze(out,aia,rotations=None,year=None):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'FROZEN').exists():
        existing = json.loads((out/'selection.json').read_text())['crs']
        assert rotations is None or {b['cr'] for b in existing}==set(rotations)
        return
    blocks,clocks = [],[]
    first,last = (START,END) if year is None else (pd.Timestamp(year,1,1),pd.Timestamp(year+1,1,1))
    for path in sorted(ARCHIVE.glob('CR*/manifest.json')):
        meta = json.loads(path.read_text())
        start,end = map(pd.Timestamp,(meta['start_utc'],meta['end_utc']))
        if start>=last or end<=first:
            continue
        if rotations is not None and meta['cr'] not in rotations:
            continue
        blocks.append(dict(cr=meta['cr'],directory=path.parent.name,start=str(start),end=str(end),event_ids=[]))
        clocks.append(pd.read_parquet(path.parent/'inputs.parquet',columns=['dt']).dt)
    assert blocks and (rotations is None or {b['cr'] for b in blocks}==set(rotations))
    assert all(a['end']==b['start'] for a,b in zip(blocks,blocks[1:]))
    (out/'selection.json').write_text(json.dumps({'crs':blocks},indent=2)+'\n')
    pd.DataFrame(columns=['event_id']).to_csv(out/'selected-events.csv',index=False)
    clock = pd.concat(clocks)
    lo,hi = clock.min()-pd.Timedelta(hours=2),clock.max()+pd.Timedelta(hours=2)
    rows = []
    for year in range(lo.year,hi.year+1):
        for path in sorted((aia/str(year)).rglob('*.fits')):
            match = AIA_NAME.fullmatch(path.name)
            if match is None or match['wave']!='0193':
                continue
            nominal = pd.Timestamp(match['date']+'T'+match['time'].ljust(6,'0'))
            if lo<=nominal<=hi:
                rows.append(dict(frame_key=f'{nominal:%Y%m%d_%H%M%S}_{len(rows):06d}',
                                 nominal_utc=nominal,fits_path=str(path)))
    assert rows
    pd.DataFrame(rows).set_index('frame_key').to_parquet(out/'paths.parquet')
    if year is not None:
        hmi = []
        for y in range(lo.year,hi.year+1):
            for path in sorted((Path('/mnt/sun/sdo/hmi/fits')/str(y)).rglob('*.fits')):
                match = HMI_NAME.fullmatch(path.name)
                if match is None or match['series'] not in ('hmi.M_720s','hmi.M_720s_nrt'):
                    continue
                # Only a shortlist key. The matcher reads and converts the actual FITS time.
                nominal = pd.Timestamp(match['date']+'T'+match['time'])-pd.Timedelta(seconds=37)
                if lo<=nominal<=hi:
                    hmi.append(dict(path=str(path),observation_utc=nominal.isoformat(),status='measured'))
        pd.DataFrame(hmi,columns=['path','observation_utc','status']).to_parquet(out/'hmi-paths.parquet',index=False)
        print(f'Frozen {len(hmi)} candidate HMI paths',flush=True)
    (out/'FROZEN').touch()
    print(f'Frozen {len(rows)} AIA paths for {len(blocks)} rotations, including source-hour padding',flush=True)


def restore_windows(out,previous,rerun):
    """Re-score with newly eligible rotations replacing previously excluded ones."""
    out.mkdir(parents=True,exist_ok=True)
    old = pd.read_csv(previous/'coverage.csv')
    new = pd.read_csv(rerun/'coverage.csv')
    replaced = set(new.loc[new.included,'cr']) & set(old.loc[~old.included,'cr'])
    (out/'restored-rotations.json').write_text(json.dumps(sorted(replaced))+'\n')
    (out/'selection.json').write_text((previous/'selection.json').read_text())
    for file in ('coverage.csv','propagation-plan.csv'):
        parts = []
        for source,use_new in [(previous,False),(rerun,True)]:
            table = pd.read_csv(source/file)
            table = table.loc[table.cr.isin(replaced)==use_new].copy()
            if file=='propagation-plan.csv':
                for column in ('control_path','prediction_path'):
                    table[column] = table[column].map(
                        lambda value: str((source/value).resolve()) if pd.notna(value) else value)
            parts.append(table)
        pd.concat(parts,ignore_index=True).to_csv(out/file,index=False)
    ledger = [pd.read_parquet(source/'coverage-ledger.parquet') for source in (previous,rerun)]
    pd.concat([ledger[0].loc[~ledger[0].cr.isin(replaced)],ledger[1].loc[ledger[1].cr.isin(replaced)]],
              ignore_index=True).to_parquet(out/'coverage-ledger.parquet',index=False)
    print(f'Restored previously excluded rotations: {sorted(replaced)}',flush=True)
    summarize(out)


def summarize(run,months=None):
    plan = pd.read_csv(run/'propagation-plan.csv')
    blocks = {r['cr']:r for r in json.loads((run/'selection.json').read_text())['crs']}
    june_coverage = pd.DataFrame()
    if months is None:
        ledger = pd.read_parquet(run/'coverage-ledger.parquet')
        june_source_hour = pd.to_datetime(ledger.hour).between(JUNE,JULY,inclusive='left')
        june_coverage = ledger.loc[june_source_hour].groupby('cr').hmi_usable.agg(['size','sum'])
        june_coverage.rename(columns={'size':'june_required','sum':'june_usable'}).join(
            pd.read_csv(run/'coverage.csv').set_index('cr')).to_csv(run/'june-source-coverage.csv')
    else:
        plan = plan.loc[plan.member.eq('m041')]
    baseline = {}
    for r in plan.loc[plan.control_path.notna()].drop_duplicates('cr').itertuples():
        frame = pd.read_parquet(run/r.control_path)
        start,end = map(pd.Timestamp,(blocks[r.cr]['start'],blocks[r.cr]['end']))
        baseline[r.cr] = frame.loc[(frame.index>=start)&(frame.index<end)].resample('h').mean()
    assert baseline
    clock = pd.date_range(min(pd.Timestamp(b['start']) for b in blocks.values()),
                          max(pd.Timestamp(b['end']) for b in blocks.values()),freq='h',inclusive='left')
    observed = {}
    for satellite,mission in SATELLITES.items():
        path, = OBSERVATIONS.glob(f'{mission}_*.parquet')
        speed = pd.read_parquet(path,columns=['V']).V.sort_index()
        speed.index = pd.to_datetime(speed.index,utc=True).tz_localize(None)
        speed = speed.loc[clock.min()-pd.Timedelta(days=60):clock.max()+pd.Timedelta(days=30)].resample('h').mean()
        if not speed.empty and speed.notna().any():
            observed[satellite] = (speed,speed_events(speed),b1_fill(speed)[1])
    samples = {'2024':(clock>=START)&(clock<pd.Timestamp('2025')),
               'June 2024':(clock>=JUNE)&(clock<JULY),
               '2024 excluding June':(clock>=START)&(clock<pd.Timestamp('2025'))&~((clock>=JUNE)&(clock<JULY)),
               '2025':(clock>=pd.Timestamp('2025'))&(clock<END)}
    june_dependent = np.zeros(len(clock),dtype=bool)
    for cr in june_coverage.index:
        start,end = map(pd.Timestamp,(blocks[cr]['start'],blocks[cr]['end']))
        june_dependent |= (clock>=start)&(clock<end)
    samples['2024 excluding rotations with June source hours'] = samples['2024']&~june_dependent
    if months is not None:
        samples = {str(month):clock.to_period('M')==month for month in months}
    rows,events = [],[]
    for member,group in plan.groupby('member'):
        selected = group.loc[group.forecast_available]
        if selected.empty:
            continue
        before,after = [],[]
        for row in selected.itertuples():
            control = baseline[row.cr]
            start,end = map(pd.Timestamp,(blocks[row.cr]['start'],blocks[row.cr]['end']))
            pred = pd.read_parquet(run/row.prediction_path)
            pred = pred.loc[(pred.index>=start)&(pred.index<end)].resample('h').mean()
            before.append(control)
            after.append(pred)
        full = pd.concat(before).sort_index().reindex(clock)
        filtered = pd.concat(after).sort_index().reindex(clock)
        domain = pd.Series(False,index=clock)
        for row in selected.itertuples():
            start,end = map(pd.Timestamp,(blocks[row.cr]['start'],blocks[row.cr]['end']))
            domain.loc[(clock>=start)&(clock<end)] = True
        for sat,(native,reference,obs_known) in observed.items():
            obs = native.reindex(clock)
            paired = domain & np.isfinite(obs) & np.isfinite(full[sat]) & np.isfinite(filtered[sat])
            for label,period in samples.items():
                keep = paired & period
                result = dict(member=member,satellite=sat,period=label,hours=int(keep.sum()))
                for name,forecast in [('full',full[sat]),('tracked',filtered[sat])]:
                    err = forecast[keep]-obs[keep]
                    result.update({name+'_rmse':np.sqrt((err**2).mean()),name+'_bias':err.mean(),
                                   name+'_r':forecast[keep].corr(obs[keep])})
                result['delta_rmse'] = result['tracked_rmse']-result['full_rmse']
                rows.append(result)
            if member not in ('m041','m076'):
                continue
            both_known = domain & b1_fill(full[sat])[1] & b1_fill(filtered[sat])[1]
            def covered(event,known,pad):
                dates = pd.date_range(event.T_start-pd.Timedelta(hours=pad),
                                      event.T_end+pd.Timedelta(hours=pad),freq='h')
                return known.reindex(dates,fill_value=False).all()
            refs = reference.loc[[covered(e,domain,12) for e in reference.itertuples()]]
            first,last = score_hss_events(refs,full[sat]),score_hss_events(refs,filtered[sat])
            for arm,forecast,hits in [('full',full[sat],first),('tracked',filtered[sat],last)]:
                predicted = speed_events(forecast)
                eligible = predicted.loc[[covered(e,both_known,24) for e in predicted.itertuples()]]
                classified = classify_events(eligible,reference,reference,obs_known,12)
                for label,period in samples.items():
                    # Assign intact events by start time, so June omission does not split a stream.
                    p = classified.T_start.isin(clock[period])
                    h = hits.T_start.isin(clock[period])
                    events.append(dict(member=member,satellite=sat,arm=arm,period=label,
                        false_alarms=int((p&classified.status.eq('false_alarm')).sum()),
                        reference_events=int(h.sum()),hits=int((h&hits.hit).sum()),
                        missed=int((h&hits.miss).sum()),unscored=int((h&~hits.n_scored).sum())))
    table = pd.DataFrame(rows)
    prefix = 'yoy' if months is None else f'm041-monthly-{months[0]}_to_{months[-1]}'
    table.to_csv(run/f'{prefix}-speed.csv',index=False)
    pd.DataFrame(events).to_csv(run/f'{prefix}-speed-only-b1.csv',index=False)
    print(table.query("satellite == 'ace' and member in ['m041','m076']").to_string(index=False),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['freeze','summarize','restore'])
    parser.add_argument('directory',type=Path)
    parser.add_argument('--aia',type=Path,default=Path('/mnt/sun/sdo/aia/L0/0193'))
    parser.add_argument('--cr',type=int,nargs='+')
    parser.add_argument('--year',type=int,choices=[2024,2026])
    parser.add_argument('--previous',type=Path)
    parser.add_argument('--rerun',type=Path)
    parser.add_argument('--months',nargs=2,metavar=('FIRST_MONTH','LAST_MONTH'),
                        help='Monthly m041 report with inclusive YYYY-MM bounds')
    args = parser.parse_args()
    if args.stage=='freeze':
        freeze(args.directory,args.aia,args.cr,args.year)
    elif args.stage=='summarize':
        months = None if args.months is None else pd.period_range(*args.months,freq='M')
        assert months is None or len(months)
        summarize(args.directory,months)
    else:
        restore_windows(args.directory,args.previous,args.rerun)
