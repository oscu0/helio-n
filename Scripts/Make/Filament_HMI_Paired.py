#!/usr/bin/env python3
"""Paired full/retained ROI experiment; no database or archived-area baseline.

Actual observation times are UTC. Areas are percent of a solar hemisphere;
field cuts are inclusive processed radial gauss. Original FITS stay on NFS.
"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from datetime import datetime, timedelta
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import re
import sys
from time import perf_counter
import warnings

import astropy.units as u
from astropy.io import fits
import numpy as np
import pandas as pd
from reproject import reproject_interp
from scipy import ndimage
import sunpy.map
from sunpy.coordinates import frames
from sunpy.physics.differential_rotation import solar_rotate_coordinate
from sunpy.map.maputils import all_coordinates_from_map, coordinate_is_on_solar_disk

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'Scripts/Make'))
from CH_Areas import idl_contour_corrected_area, idl_polygon_mask, idl_region_mask, idl_relative_corrected_sphere_area
import Filament_HMI_Ensemble as reference
from Filament_HMI_Pilot import cut_statistics
from Library.Filaments import compute_hmi_input
from Library.SW.Ballistic import cube_stats, propagate_ballistic
from Library.SW.Config import load_empirical_spec
from Library.SW.Coords import compute_rotation_state
from Library.SW.Inputs import build_model_input_series
from Library.SW.Stats import compute_comparison_stats, score_hss_events
from Library.SW.Visualization import build_satellite_comparison_frame
from SW_False_Alarms import SATELLITES, b1_fill, classify_events, known_plasma_hours, speed_events

FIXED = ('20130906_0730','20140102_0100','20230108_1400')
MEASUREMENT_VERSION = 2


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,default=str)+'\n')


def process_jobs(function,jobs,workers):
    """Bound pending work so an unexpected failure cannot drain a whole run."""
    iterator = iter(jobs)
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as executor:
        pending = set()
        for _ in range(2*workers):
            job = next(iterator,None)
            if job is None:
                break
            pending.add(executor.submit(function,job))
        while pending:
            completed,_ = wait(pending,return_when=FIRST_COMPLETED)
            for future in completed:
                pending.remove(future)
                yield future.result()
                job = next(iterator,None)
                if job is not None:
                    pending.add(executor.submit(function,job))


def observation_header(filename):
    """Instrument reference time, without decoding image data or unrelated cards."""
    if not isinstance(filename,str):
        return {'path':None,'header_status':'missing_file'}
    path = Path(filename)
    result = {'path':str(path),'header_status':'read'}
    if not path.is_file():
        return {**result,'header_status':'missing_file'}
    if path.stat().st_size<2880 or path.stat().st_size%2880:
        return {**result,'header_status':'invalid_size'}
    with fits.open(path,memmap=True,lazy_load_hdus=True) as hdus:
        headers = [h.header.copy() for h in hdus if h.header.get('NAXIS',0)>=2]
    assert len(headers)==1,(filename,len(headers))
    h = headers[0]
    raw = str(h.get('T_OBS',''))
    result.update(t_obs_raw=raw,date_obs_raw=str(h.get('DATE-OBS',h.get('DATE_OBS',''))),
                  t_rec_raw=str(h.get('T_REC','')),quality=h.get('QUALITY'),
                  exposure_seconds=pd.to_numeric(h.get('EXPTIME'),errors='coerce'))
    rollover = re.fullmatch(r'(\d{4})\.(\d{2})\.(\d{2})_(\d{2}):(\d{2}):60(?:\.0*)?_TAI',raw)
    if rollover:
        canonical = datetime(*map(int,rollover.groups()))+timedelta(minutes=1)
        h['T_OBS'] = canonical.strftime('%Y.%m.%d_%H:%M:%S_TAI')
    keys = ('TELESCOP','INSTRUME','DETECTOR','WAVELNTH','WAVEUNIT','CTYPE1','CTYPE2',
            'CUNIT1','CUNIT2','T_OBS','T_REC','DATE-OBS','DATE_OBS','TIMESYS','DATE-AVG','DATE_AVG')
    m = sunpy.map.Map(np.zeros((1,1),dtype=np.uint8),{k:h[k] for k in keys if k in h})
    result.update(observation_utc=m.reference_date.utc.isot,exposure_start_utc=m.date.utc.isot,
                  time_field='T_OBS' if raw else 'DATE-OBS_fallback')
    return result


def nearest_hmi(aia_time,headers):
    good = headers.loc[headers.header_status.eq('read')].copy()
    if good.empty:
        return None,np.nan
    good['offset'] = (pd.to_datetime(good.observation_utc,format='mixed')-pd.Timestamp(aia_time)).dt.total_seconds()/60
    good['distance'] = good.offset.abs()
    row = good.sort_values(['distance','path']).iloc[0]
    return (str(row.path),float(row.offset)) if row.distance<=30 else (None,float(row.offset))


def one_snapshot_per_hour(headers):
    """Earliest actual exposure per UTC floor-hour; no area/HMI-based selection."""
    selected = headers.copy()
    selected['_time'] = pd.to_datetime(selected.observation_utc,format='mixed')
    selected['hour'] = selected._time.dt.floor('h')
    selected = selected.sort_values(['hour','_time','path','frame_key']).drop_duplicates('hour')
    return selected.drop(columns='_time').reset_index(drop=True)


def area_geometry(m):
    roi,radius,x,y,b0 = idl_region_mask(m,m.data.shape)
    angle = np.deg2rad(np.arange(361,dtype=float))
    disk = idl_polygon_mask(np.cos(angle)*radius+x,np.sin(angle)*radius+y,m.data.shape)
    return {'roi':roi,'radius':radius,'x':x,'y':y,'b0':b0,
            'min_pixels':round(disk.sum()*.004),'factor':100/(2*np.pi*radius**2)}


def component_areas(display_mask,geometry):
    """Existing contour correction on component boxes; global cutoff/coordinates."""
    mask = display_mask & np.flipud(geometry['roi'])
    labels,count = ndimage.label(mask,structure=np.ones((3,3)))
    native = np.flipud(labels)
    sizes = np.bincount(labels.ravel(),minlength=count+1)
    areas = np.zeros(count+1)
    boxes = ndimage.find_objects(native)
    for component,box in enumerate(boxes,1):
        if sizes[component]<geometry['min_pixels']:
            continue
        rows,columns = box
        area = idl_contour_corrected_area(native[box]==component,geometry['radius'],
            geometry['x']-columns.start,geometry['y']-rows.start,geometry['b0'],geometry['min_pixels'])
        areas[component] = area*geometry['factor']
    return labels,areas,sizes


def whole_component_areas(display_full,geometry):
    """Whole-image candidate IDs, with unchanged ROI-piece area contributions."""
    labels,count = ndimage.label(display_full,structure=np.ones((3,3)))
    sizes = np.bincount(labels.ravel(),minlength=count+1)
    roi = np.flipud(geometry['roi'])
    roi_sizes = np.bincount(labels[display_full & roi],minlength=count+1)
    pieces,piece_areas,_ = component_areas(display_full,geometry)
    index = np.arange(1,len(piece_areas))
    parents = np.asarray(ndimage.maximum(labels,labels=pieces,index=index) if len(index) else [],dtype=int)
    # Clipping may split a whole candidate. Keep the original piece-size
    # rejection and contour correction, then assign their sum to that parent.
    areas = np.bincount(parents,weights=piece_areas[1:],minlength=count+1)
    return labels,areas,sizes,roi_sizes


def photometric_mask(m,geometry):
    scaled = m.data.astype(np.float32)/np.float32(m.meta['EXPTIME'])
    minimum = scaled.min()
    scaled = np.clip(np.float32(255.9999)*(scaled-minimum)/(np.float32(1500)-minimum),0,255).astype(np.uint8)
    # Preserve the original float32 disk used for photometric normalization;
    # the area-size cutoff above uses the original float64 disk separately.
    angle = np.deg2rad(np.arange(361,dtype=np.float32))
    disk = idl_polygon_mask(np.cos(angle)*geometry['radius']+geometry['x'],
        np.sin(angle)*geometry['radius']+geometry['y'],scaled.shape)
    fraction = .25 if pd.Timestamp(m.reference_date.utc.isot)<pd.Timestamp('2019-01-01') else .30
    full = np.flipud((scaled<float(scaled[disk].mean())*fraction)&disk)
    return full,full & np.flipud(geometry['roi']),fraction


def coordinate_fields(aia):
    coords = all_coordinates_from_map(aia)
    hpc = coords.transform_to(frames.Helioprojective(observer=aia.observer_coordinate))
    rho = np.sqrt(hpc.Tx.to_value(u.deg)**2+hpc.Ty.to_value(u.deg)**2)
    mu = np.flipud(np.cos(np.arcsin(np.clip(rho/aia.rsun_obs.to_value(u.deg),0,1))).astype(np.float32))
    valid = np.flipud(coordinate_is_on_solar_disk(coords)) & (mu>=.5)
    return mu,valid


def magnetic_input(aia,hmi,mu,historical_valid):
    """One HMI load and one coordinate transform for field and finite support."""
    planes = np.stack((hmi.data,np.isfinite(hmi.data).astype(np.float32)))
    projected,_ = reproject_interp((planes,hmi.wcs),aia.wcs,shape_out=(2,*aia.data.shape))
    los = np.nan_to_num(np.flipud(projected[0].astype(np.float32)),nan=0.)
    support = ndimage.binary_erosion(np.flipud(projected[1])>=1-1e-6,structure=np.ones((9,9)))
    vf = historical_valid.astype(float)
    numerator = ndimage.gaussian_filter(los*vf,sigma=1.)
    denominator = ndimage.gaussian_filter(vf,sigma=1.)
    smoothed = np.zeros_like(los,dtype=np.float32)
    present = denominator>0
    smoothed[present] = numerator[present]/denominator[present]
    radial = np.zeros_like(los,dtype=np.float32)
    radial[historical_valid] = smoothed[historical_valid]/mu[historical_valid]
    return radial,historical_valid & support


def magnetic_decisions(values,rules):
    intervals = set(zip(rules.lower_G,rules.upper_G))|{(0.,np.inf),(5.,np.inf)}
    statistics = {key:cut_statistics(values,*key) for key in sorted(intervals)}
    rows = []
    for r in rules.itertuples(index=False):
        stats = statistics[(r.lower_G,r.upper_G)]
        balance = stats['imbalance']
        if r.method=='historical_joint':
            full,five = statistics[(0.,np.inf)]['imbalance'],statistics[(5.,np.inf)]['imbalance']
            balance = max(full,five) if np.isfinite([full,five]).all() else np.nan
        rows.append({'member':r.member,**stats,'decision_imbalance':balance,
                     'rejected':bool(balance<=r.imbalance_max)})
    return rows,statistics


def retained_areas(areas,rejected):
    full = float(areas.sum())
    result = np.array([float(areas[~r].sum()) if r.any() else full for r in rejected])
    assert (result>=0).all() and (result<=full+1e-10).all()
    return full,result


def frame_rejected(directory,cache):
    """Tracked runs keep immutable geometry and separate passage decisions."""
    override = directory/'track-rejected.npy'
    rejected = np.load(override) if override.exists() else cache['rejected']
    assert rejected.shape==cache['rejected'].shape and rejected.dtype==bool
    return rejected


def coverage_gate(ledger,minimum=.75):
    assert ledger.snapshot_id.is_unique
    total = len(ledger)
    usable = int(ledger.hmi_usable.sum())
    return {'required_snapshots':total,'usable_snapshots':usable,
            'fill_fraction':usable/total if total else np.nan,
            'included':bool(total and usable/total>=minimum)}


def hourly_inputs(frames,effects,clock,member):
    """Use the same single selected exposure in both arms; retain real zeros."""
    data = frames[['frame_key','observation_utc','full_area_pct']].copy()
    values = effects.loc[effects.member.eq(member),['frame_key','retained_area_pct']]
    data = data.merge(values,on='frame_key',how='left',validate='one_to_one')
    assert data.loc[data.full_area_pct.notna(),'retained_area_pct'].notna().all()
    data['hour'] = pd.to_datetime(data.observation_utc,format='mixed').dt.floor('h')
    assert data.hour.is_unique,'More than one measured AIA exposure in a UTC hour'
    hourly = data.set_index('hour')[['full_area_pct','retained_area_pct']]
    full,cleaned = clock.copy(),clock.copy()
    full['ch_relative_area'] = full.dt.map(hourly.full_area_pct)
    cleaned['ch_relative_area'] = cleaned.dt.map(hourly.retained_area_pct)
    assert np.array_equal(full.ch_relative_area.isna(),cleaned.ch_relative_area.isna())
    return full,cleaned


def select(args):
    out = args.output_dir
    old = json.loads((args.previous/'selection.json').read_text())
    selected = [r for r in old['crs'] if args.cr is None or r['cr'] in args.cr]
    assert selected and (args.cr is None or set(args.cr)=={r['cr'] for r in selected})
    paths = pd.read_parquet(args.paths)
    nominal = (pd.DatetimeIndex(paths.nominal_utc) if 'nominal_utc' in paths else
               pd.to_datetime(paths.index,format='%Y%m%d_%H%M'))
    hours = set()
    for block in selected:
        clock = pd.read_parquet(args.archive/block['directory']/'inputs.parquet',columns=['dt','forecast_dt'])
        assert clock.dt.dt.floor('h').eq(clock.dt).all()
        hours.update(clock.dt)
    take = np.zeros(len(paths),dtype=bool)
    for block in selected:
        clock = pd.read_parquet(args.archive/block['directory']/'inputs.parquet',columns=['dt'])
        take |= (nominal>=clock.dt.min()-pd.Timedelta(hours=2)) & (nominal<=clock.dt.max()+pd.Timedelta(hours=2))
    candidates = paths.loc[take].copy()
    with ThreadPoolExecutor(max_workers=12) as pool:
        headers = list(pool.map(observation_header,candidates.fits_path))
    aias = pd.DataFrame(headers)
    aias['frame_key'] = candidates.index.to_numpy()
    aias['hour'] = pd.to_datetime(aias.get('observation_utc'),format='mixed').dt.floor('h')
    aias = aias.loc[aias.header_status.eq('read') & aias.hour.isin(hours)].copy()
    aias.to_parquet(out/'aia-header-candidates.parquet',index=False)
    bad_exposure = ~np.isfinite(aias.exposure_seconds) | aias.exposure_seconds.le(0)
    aias.loc[bad_exposure].to_parquet(out/'aia-invalid-exposure.parquet',index=False)
    print(f'Excluded {int(bad_exposure.sum())} AIA headers with invalid exposure',flush=True)
    aias = aias.loc[~bad_exposure]
    aias = one_snapshot_per_hour(aias)
    aias.to_parquet(out/'aia-headers.parquet',index=False)
    inventory = pd.read_parquet(args.hmi_inventory)
    inventory = inventory.loc[inventory.status.eq('measured')].copy()
    inventory['start_utc'] = pd.to_datetime(inventory.observation_utc,format='mixed')
    inventory = inventory.sort_values(['start_utc','path']).reset_index(drop=True)
    starts = pd.DatetimeIndex(inventory.start_utc)
    wanted,nearby = set(),{}
    for r in aias.itertuples(index=False):
        time = pd.Timestamp(r.observation_utc)
        left = starts.searchsorted(time-pd.Timedelta(hours=2))
        right = starts.searchsorted(time+pd.Timedelta(hours=2),side='right')
        options = inventory.iloc[left:right].path.tolist()
        wanted.update(options)
        nearby[r.frame_key] = options
    with ThreadPoolExecutor(max_workers=12) as pool:
        hmih = pd.DataFrame(list(pool.map(observation_header,sorted(wanted))))
    hmih.to_parquet(out/'hmi-headers.parquet',index=False)
    indexed_hmi = hmih.set_index('path',drop=False)
    tasks = []
    for r in aias.itertuples(index=False):
        subset = indexed_hmi.loc[nearby[r.frame_key]].reset_index(drop=True)
        chosen,offset = nearest_hmi(r.observation_utc,subset)
        tasks.append({'frame_key':r.frame_key,'fits_path':r.path,'hmi_path':chosen,
                      'observation_utc':r.observation_utc,'header_offset_minutes':offset,
                      'hour':str(r.hour)})
    ledgers = []
    for block in selected:
        clock = pd.read_parquet(args.archive/block['directory']/'inputs.parquet',columns=['dt','forecast_dt'])
        clock.to_parquet(out/f"clock-{block['cr']}.parquet",index=False)
        expected = set(clock.dt)
        rows = [{'cr':block['cr'],'snapshot_id':r['frame_key'],'frame_key':r['frame_key'],'hour':r['hour']}
                for r in tasks if pd.Timestamp(r['hour']) in expected]
        present = {pd.Timestamp(r['hour']) for r in rows}
        rows += [{'cr':block['cr'],'snapshot_id':'missing_'+t.strftime('%Y%m%d_%H%M'),
                  'frame_key':None,'hour':str(t)} for t in sorted(expected-present)]
        ledgers.extend(rows)
    pd.DataFrame(ledgers).to_parquet(out/'required-snapshots.parquet',index=False)
    events = pd.read_csv(args.previous/'selected-events.csv')
    event_ids = {key for block in selected for key in block['event_ids']}
    events.loc[events.event_id.isin(event_ids)].to_csv(out/'selected-events.csv',index=False)
    write_json(out/'selection.json',{'crs':selected,'tasks':tasks,'source_baseline':'same-image full/retained ROI areas',
        'coverage_minimum':.75,'match_tolerance_minutes':30,'input_mirror':False,
        'measurement_version':MEASUREMENT_VERSION,'magnetic_domain':'whole_visible_component',
        'sampling':'earliest actual observation in each UTC floor-hour; path/frame-key tie break'})
    print(f'Selected {len(tasks)} unique images for {len(selected)} CR blocks',flush=True)


def confirmed_read_failure(task,role):
    failure = task.get('read_failures',{}).get(role)
    if failure is not None:
        path = task['fits_path' if role=='aia' else 'hmi_path']
        assert failure['path']==path
        assert failure['status'] in ('unreadable_compressed_fits','invalid_fits_header','truncated_fits_data')
        assert reference.sha256(path)==failure['sha256'],'Changed excluded FITS: '+path
    return failure


def measure(job):
    task,out = job
    destination = out/'frames'/task['frame_key']
    done = destination/'status.json'
    if done.exists():
        saved = json.loads(done.read_text())
        assert saved.get('measurement_version')==MEASUREMENT_VERSION,'Incompatible measurement cache: '+str(done)
        return saved
    destination.mkdir(parents=True,exist_ok=True)
    started = perf_counter()
    aia_failure = confirmed_read_failure(task,'aia')
    if aia_failure is not None:
        # A failed image is unknown area, never a genuine zero or a removed row.
        effects = pd.DataFrame({'frame_key':task['frame_key'],'member':reference.members().member,
            'full_area_pct':np.nan,'retained_area_pct':np.nan,'removed_components':np.nan})
        effects.to_parquet(destination/'areas.parquet',index=False)
        status = {'frame_key':task['frame_key'],'observation_utc':task['observation_utc'],
            'fits_path':task['fits_path'],'hmi_path':task['hmi_path'],
            'aia_sha256':aia_failure['sha256'],'read_failure':aia_failure,
            'full_area_pct':np.nan,'hmi_usable':False,'status':'unreadable_AIA',
            'threshold_fraction':np.nan,'components':None,'seconds':perf_counter()-started,
            'measurement_version':MEASUREMENT_VERSION,'magnetic_domain':'whole_visible_component'}
        write_json(done,status)
        return status
    aia = sunpy.map.Map(task['fits_path'])
    if 'observation_utc' in task:
        assert pd.Timestamp(aia.reference_date.utc.isot)==pd.Timestamp(task['observation_utc'])
    geometry = area_geometry(aia)
    full,production,fraction = photometric_mask(aia,geometry)
    labels,areas,sizes,roi_sizes = whole_component_areas(full,geometry)
    mu,historical_valid = coordinate_fields(aia)
    valid = np.zeros_like(historical_valid)
    rules = reference.members()
    rejected = np.zeros((len(rules),len(areas)),dtype=bool)
    status = {'frame_key':task['frame_key'],'observation_utc':aia.reference_date.utc.isot,
              'full_area_pct':float(areas.sum()),'hmi_usable':False,'status':'unmatched_HMI',
              'threshold_fraction':fraction,'components':int(np.count_nonzero(roi_sizes[1:])),
              'full_disk_components':len(areas)-1,'fits_path':task['fits_path'],
              'hmi_path':task['hmi_path'],'aia_sha256':reference.sha256(task['fits_path']),
              'measurement_version':MEASUREMENT_VERSION,'magnetic_domain':'whole_visible_component',
              'assessed_components':0,'unassessed_roi_area_pct':float(areas.sum())}
    radial = np.full_like(mu,np.nan)
    stats,components = [],[]
    hmi_failure = confirmed_read_failure(task,'hmi')
    if hmi_failure is not None:
        status.update(status='unreadable_HMI',read_failure=hmi_failure,hmi_sha256=hmi_failure['sha256'])
    if task['hmi_path'] is not None and hmi_failure is None:
        hmi = sunpy.map.Map(task['hmi_path'])
        rollover = reference.verified_hmi_rollover(hmi)
        with warnings.catch_warnings():
            if rollover:
                warnings.filterwarnings('ignore',message=reference.ROLLOVER_WARNING,category=reference.ErfaWarning)
            offset = (pd.Timestamp(hmi.reference_date.utc.isot)-pd.Timestamp(aia.reference_date.utc.isot)).total_seconds()/60
            assert abs(offset)<=30,(task['frame_key'],offset)
            radial,valid = magnetic_input(aia,hmi,mu,historical_valid)
        status.update(hmi_offset_minutes=offset,hmi_sha256=reference.sha256(task['hmi_path']),**rollover)
        roi = np.flipud(geometry['roi'])
        fraction_valid = float(valid[roi].mean())
        status.update(roi_valid_fraction=fraction_valid,hmi_usable=fraction_valid>=.9,
                      status='measured' if fraction_valid>=.9 else 'insufficient_ROI_field_support')
        for component in np.flatnonzero(roi_sizes[1:])+1:
            pixels = labels==component
            values = radial[pixels & valid].astype(np.float64)
            f = len(values)/sizes[component]
            decisions,intervals = magnetic_decisions(values,rules)
            assessed = bool(f>=.9 and status['hmi_usable'])
            rejected[:,component] = [d['rejected'] and assessed for d in decisions]
            components.append({'component_id':component,'pixels':int(sizes[component]),'valid_fraction':f,
                               'roi_pixels':int(roi_sizes[component]),'valid_pixels':len(values),
                               'area_pct':float(areas[component]),'assessed':assessed})
            stats.extend({'component_id':component,'lower_G':low,'upper_G':up,**s} for (low,up),s in intervals.items())
        status['assessed_components'] = sum(c['assessed'] for c in components)
        status['unassessed_roi_area_pct'] = sum(c['area_pct'] for c in components if not c['assessed'])
    full_area,retained = retained_areas(areas,rejected)
    effects = pd.DataFrame({'frame_key':task['frame_key'],'member':rules.member,
        'full_area_pct':full_area,'retained_area_pct':retained,
        'removed_components':rejected[:,1:].sum(axis=1)})
    effects.to_parquet(destination/'areas.parquet',index=False)
    pd.DataFrame(stats,columns=['component_id','lower_G','upper_G','retained_pixels','signed_sum_G','unsigned_sum_G','imbalance']).to_parquet(destination/'field-cuts.parquet',index=False)
    pd.DataFrame(components,columns=['component_id','pixels','roi_pixels','valid_pixels','valid_fraction','area_pct','assessed']).to_parquet(destination/'components.parquet',index=False)
    scale_x = abs(aia.scale.axis1.to_value(u.rad/u.pix))*aia.dsun.to_value(u.Mm)
    scale_y = abs(aia.scale.axis2.to_value(u.rad/u.pix))*aia.dsun.to_value(u.Mm)
    roi = np.flipud(geometry['roi'])
    weight = np.zeros_like(mu,dtype=np.float64)
    weight[roi] = scale_x*scale_y/mu[roi]
    yy,xx = np.nonzero(roi)
    crop = (slice(yy.min(),yy.max()+1),slice(xx.min(),xx.max()+1))
    np.savez_compressed(destination/'masks.npz',full=full,labels=labels,rejected=rejected,
        component_areas=areas,component_pixels=sizes,component_roi_pixels=roi_sizes,
        measurement_version=MEASUREMENT_VERSION,roi=roi,weight=weight,radial_roi=radial[crop],valid_roi=valid[crop],
        crop_origin=np.array([yy.min(),xx.min()]))
    write_json(destination/'map.json',{'meta':dict(aia.meta),'shape':list(aia.data.shape),
        'observation_utc':status['observation_utc'],'pixel_Mm':min(scale_x,scale_y),
        'magnetic_domain':'whole_visible_component','source_area_domain':'ROI only',
        'radial_cache_domain':'ROI crop only'})
    status['seconds'] = perf_counter()-started
    write_json(done,status)
    return status


def collect(args):
    tasks = json.loads((args.output_dir/'selection.json').read_text())['tasks']
    assert pd.to_datetime([t['observation_utc'] for t in tasks],format='mixed').floor('h').is_unique
    failures = json.loads(args.read_failures.read_text()) if args.read_failures is not None else {}
    for task in tasks:
        task['read_failures'] = {role:failures[task[key]] for role,key in
            [('aia','fits_path'),('hmi','hmi_path')] if task[key] in failures}
    reports = []
    for r in process_jobs(measure,[(t,args.output_dir) for t in tasks],args.image_workers):
        reports.append(r)
        if len(reports)%25==0 or len(reports)==len(tasks):
            pd.DataFrame(reports).to_parquet(args.output_dir/'frames.parquet',index=False)
            print(f'Images {len(reports)}/{len(tasks)}; last {r["seconds"]:.2f}s',flush=True)
    frames = pd.DataFrame(reports)
    frames.to_parquet(args.output_dir/'frames.parquet',index=False)
    effects = pd.concat([pd.read_parquet(args.output_dir/'frames'/t['frame_key']/'areas.parquet') for t in tasks],ignore_index=True)
    effects.to_parquet(args.output_dir/'areas.parquet',index=False)


def prepare(args):
    out = args.output_dir
    frames = pd.read_parquet(out/'frames.parquet')
    assert pd.to_datetime(frames.observation_utc,format='mixed').dt.floor('h').is_unique
    effects = pd.read_parquet(out/'areas.parquet')
    ledger = pd.read_parquet(out/'required-snapshots.parquet')
    ledger = ledger.merge(frames[['frame_key','hmi_usable']],on='frame_key',how='left',validate='many_to_one')
    ledger['hmi_usable'] = ledger.hmi_usable.eq(True)
    ledger.to_parquet(out/'coverage-ledger.parquet',index=False)
    blocks = json.loads((out/'selection.json').read_text())['crs']
    reports = []
    for block in blocks:
        clock = pd.read_parquet(out/f"clock-{block['cr']}.parquet")
        keys = ledger.loc[ledger.cr.eq(block['cr']),'frame_key'].dropna()
        group = frames.loc[frames.frame_key.isin(keys)]
        block_effects = effects.loc[effects.frame_key.isin(keys)]
        coverage = coverage_gate(ledger.loc[ledger.cr.eq(block['cr'])].copy())
        reports.append({'cr':block['cr'],**coverage})
        directory = out/'inputs'/block['directory']
        directory.mkdir(parents=True,exist_ok=True)
        if group.empty:
            missing = clock.assign(ch_relative_area=np.nan)
            for name in ['full',*reference.members().member]:
                missing.to_parquet(directory/f'{name}.parquet',index=False)
            continue
        wide = block_effects.pivot(index='frame_key',columns='member',values='retained_area_pct')
        joined = group.set_index('frame_key')[['observation_utc','full_area_pct']].join(wide)
        joined['hour'] = pd.to_datetime(joined.observation_utc,format='mixed').dt.floor('h')
        assert joined.hour.is_unique
        hourly = joined.set_index('hour')[['full_area_pct',*reference.members().member]]
        full = clock.copy()
        full['ch_relative_area'] = full.dt.map(hourly.full_area_pct)
        full.to_parquet(directory/'full.parquet',index=False)
        for member in reference.members().member:
            retained = clock.copy()
            retained['ch_relative_area'] = retained.dt.map(hourly[member])
            assert np.array_equal(full.ch_relative_area.isna(),retained.ch_relative_area.isna())
            if args.pilot:
                expected_full,expected_retained = hourly_inputs(group,block_effects,clock,member)
                pd.testing.assert_frame_equal(full,expected_full,check_exact=True)
                pd.testing.assert_frame_equal(retained,expected_retained,check_exact=True)
            retained.to_parquet(directory/f'{member}.parquet',index=False)
        # Explicit no-removal assembly identity, including zero-area hours.
        identity = block_effects.loc[block_effects.member.eq('m001')].copy()
        identity['retained_area_pct'] = identity.full_area_pct
        full,unchanged = hourly_inputs(group,identity,clock,'m001')
        pd.testing.assert_frame_equal(full,unchanged,check_exact=True)
    pd.DataFrame(reports).to_csv(out/'coverage.csv',index=False)
    print(pd.DataFrame(reports).to_string(index=False),flush=True)


def temporal_pair(job):
    previous,current,out = job
    left,right = out/'frames'/previous['frame_key'],out/'frames'/current['frame_key']
    interval = (pd.Timestamp(current['observation_utc'])-pd.Timestamp(previous['observation_utc'])).total_seconds()
    base = {'previous':previous['frame_key'],'current':current['frame_key'],'elapsed_hours':interval/3600}
    if not previous['hmi_usable'] or not current['hmi_usable'] or interval<=0 or interval>7200:
        return [{**base,'member':'all','qc_status':'gap_or_unassessed','suppression_discontinuity':False}]
    p,c = np.load(left/'masks.npz'),np.load(right/'masks.npz')
    pm,cm = json.loads((left/'map.json').read_text()),json.loads((right/'map.json').read_text())
    oldmap = sunpy.map.Map(np.zeros(pm['shape'],dtype=np.uint8),pm['meta'])
    newmap = sunpy.map.Map(np.zeros(cm['shape'],dtype=np.uint8),cm['meta'])
    roi = c['roi']
    y,x = np.nonzero(roi)
    radius = 5.*interval/1000/cm['pixel_Mm']+1.  # 5 km/s surface tolerance, plus one resampling pixel.
    halo = int(np.ceil(radius))+2
    y0,y1 = max(0,y.min()-halo),min(roi.shape[0],y.max()+halo+1)
    x0,x1 = max(0,x.min()-halo),min(roi.shape[1],x.max()+halo+1)
    yy,xx = np.mgrid[y0:y1,x0:x1]
    # Cached masks use display coordinates; SunPy pixels use native FITS y.
    world = newmap.pixel_to_world(xx.ravel()*u.pix,(roi.shape[0]-1-yy.ravel())*u.pix)
    rotated = solar_rotate_coordinate(world,observer=oldmap.observer_coordinate,model='rigid')
    px,py = oldmap.world_to_pixel(rotated)
    coordinates = np.array([p['full'].shape[0]-1-py.to_value(u.pix),px.to_value(u.pix)])
    moved_full = ndimage.map_coordinates(p['full'].astype(np.uint8),coordinates,order=0,mode='constant',cval=0,prefilter=False).reshape(xx.shape).astype(bool)
    moved_labels = ndimage.map_coordinates(p['labels'],coordinates,order=0,mode='constant',cval=0,prefilter=False).reshape(xx.shape)
    section = (slice(y0,y1),slice(x0,x1))
    weight = c['weight'][section]
    current_full = c['full'][section]
    current_labels = c['labels'][section]
    def bounds(mask):
        if not mask.any():
            return 0.,0.
        low = ndimage.distance_transform_edt(mask)>radius
        high = ndimage.distance_transform_edt(~mask)<=radius
        return float(weight[low].sum()),float(weight[high].sum())
    lo,hi = bounds(moved_full)
    original = float(weight[current_full].sum())
    original_ok = lo-1e-7<=original<=hi+1e-7
    previous_rejected,current_rejected = frame_rejected(left,p),frame_rejected(right,c)
    cache,rows = {},[]
    for n,member in enumerate(reference.members().member):
        old_reject,new_reject = previous_rejected[n],current_rejected[n]
        key = (old_reject.tobytes(),new_reject.tobytes())
        if key not in cache:
            before = moved_full & ~old_reject[moved_labels]
            after = current_full & ~new_reject[current_labels]
            lower,upper = bounds(before)
            area = float(weight[after].sum())
            cache[key] = {'original_consistent':original_ok,'retained_area_Mm2':area,
                'permitted_min_Mm2':lower,'permitted_max_Mm2':upper,
                'suppression_discontinuity':bool(original_ok and not lower-1e-7<=area<=upper+1e-7)}
        rows.append({**base,'member':member,'qc_status':'evaluated',**cache[key]})
    return rows


def temporal_qc(args):
    frames = pd.read_parquet(args.output_dir/'frames.parquet').sort_values('observation_utc')
    jobs = [(a,b,args.output_dir) for a,b in zip(frames.to_dict('records')[:-1],frames.to_dict('records')[1:])]
    rows = []
    for i,records in enumerate(process_jobs(temporal_pair,jobs,min(args.image_workers,24)),1):
        rows.extend(records)
        if i%100==0:
            print(f'Temporal QC {i}/{len(jobs)}',flush=True)
    pd.DataFrame(rows).to_parquet(args.output_dir/'temporal-qc.parquet',index=False)


def propagate_one(job):
    manifest,input_path,destination = job
    done = destination.with_suffix('.json')
    if done.exists():
        return json.loads(done.read_text())
    started = perf_counter()
    meta = json.loads(manifest.read_text())
    config = meta['config']
    prepared = reference.prepare_speed(pd.read_parquet(input_path),meta)
    model = load_empirical_spec()
    targets = pd.read_parquet(manifest.parent/'series.parquet')['satellite']
    grid,speed,_ = propagate_ballistic(df_v_run=prepared['df_v'],
        sim_start=min(prepared['sim_start'],pd.Timestamp(meta['start_utc'])),
        sim_end=max(prepared['sim_end'],pd.Timestamp(meta['end_utc'])),
        output_step_minutes=config['output_step_minutes'],rotation_state=compute_rotation_state(config['phi_step_minutes']),
        r0=config['r0'],r_max=config['r_max'],r_step=config['r_step'],
        maximum_source_gap_hours=config['maximum_input_gap_hours'],show_progress=False)
    slow = cube_stats(speed,model.slow_sw_speed(grid.time_axis)).slow_wind_mask
    columns = {}
    for satellite in SATELLITES:
        comparison = build_satellite_comparison_frame(grid.time_axis,grid.phi_axis,grid.r_axis,speed,slow,
            df_sat=targets[satellite][['phi_target','r_target']])
        columns[satellite] = comparison.v_predict_raw.reindex(targets.index)
    destination.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(columns).to_parquet(destination)
    report = {'cr':meta['cr'],'seconds':perf_counter()-started,'input':str(input_path)}
    write_json(done,report)
    return report


def propagate(args):
    out = args.output_dir
    coverage = pd.read_csv(out/'coverage.csv').set_index('cr')
    blocks = json.loads((out/'selection.json').read_text())['crs']
    plans,jobs = [],[]
    for block in blocks:
        cr = block['cr']
        if not coverage.loc[cr,'included']:
            plans.extend({'cr':cr,'member':m,'status':'excluded_below_75pct','forecast_available':False}
                         for m in reference.members().member)
            continue
        manifest = args.archive/block['directory']/'manifest.json'
        meta = json.loads(manifest.read_text())
        fullpath = out/'inputs'/block['directory']/'full.parquet'
        full = reference.prepare_speed(pd.read_parquet(fullpath),meta)
        digest = reference.speed_digest(full,meta)
        control = out/'predictions'/block['directory']/f'{digest}.parquet'
        jobs.append((manifest,fullpath,control))
        unique = {digest:(control,full)}
        for member in reference.members().member:
            inputpath = fullpath.with_name(f'{member}.parquet')
            prepared = reference.prepare_speed(pd.read_parquet(inputpath),meta)
            change = reference.speed_comparison(full,prepared)
            hashed = reference.speed_digest(prepared,meta)
            available = not change['skip_propagation']
            destination = out/'predictions'/block['directory']/f'{hashed}.parquet'
            status = 'propagated'
            if hashed in unique:
                destination,previous = unique[hashed]
                pd.testing.assert_frame_equal(prepared['df_v'],previous['df_v'],check_exact=True)
                assert prepared['sim_start']==previous['sim_start'] and prepared['sim_end']==previous['sim_end']
                status,available = 'shared_identical_input',True
            elif change['skip_propagation']:
                status,available = 'unpropagated_le_5kms',False
            else:
                unique[hashed] = (destination,prepared)
                jobs.append((manifest,inputpath,destination))
            plans.append({'cr':cr,'member':member,'status':status,'forecast_available':available,
                'prediction_path':str(destination.relative_to(out)),'control_path':str(control.relative_to(out)),**change})
    pd.DataFrame(plans).to_csv(out/'propagation-plan.csv',index=False)
    for i,result in enumerate(process_jobs(propagate_one,jobs,args.propagation_workers),1):
        print(f'Propagation {i}/{len(jobs)}: {result}',flush=True)
    # Independent legacy propagation of the same new full-area input verifies
    # the optimized runner's consumer, without comparing against old forecasts.
    if jobs and args.pilot:
        manifest,inputpath,control = jobs[0]
        check = out/'validation'/'legacy-full-control.parquet'
        reference.propagate_job((manifest,inputpath,check,False))
        pd.testing.assert_frame_equal(pd.read_parquet(control),pd.read_parquet(check),check_exact=True)
        write_json(out/'validation'/'propagation-equivalence.json',{'same_new_full_input':True,'maximum_difference_km_s':0.})


def score(args):
    """Merge contiguous CR predictions before B1 detection; retain explicit gaps."""
    out = args.output_dir
    plan = pd.read_csv(out/'propagation-plan.csv')
    blocks = json.loads((out/'selection.json').read_text())['crs']
    metadata = {b['cr']:json.loads((args.archive/b['directory']/'manifest.json').read_text()) for b in blocks}
    if 'control_path' not in plan or plan.control_path.notna().sum()==0:
        write_json(out/'scoring-exclusions.json',{'reason':'no included source block','blocks':len(blocks)})
        pd.DataFrame(columns=['satellite','member','outcome']).to_csv(out/'scores.csv',index=False)
        return
    paths = {}
    for r in plan.loc[plan.control_path.notna()].itertuples(index=False):
        paths[r.control_path] = r.cr
        if r.forecast_available:
            paths[r.prediction_path] = r.cr
    hourly_cache = {}
    for path,cr in paths.items():
        frame = pd.read_parquet(out/path)
        start,end = pd.Timestamp(metadata[cr]['start_utc']),pd.Timestamp(metadata[cr]['end_utc'])
        hourly_cache[path] = frame.loc[(frame.index>=start)&(frame.index<end)].sort_index().resample('h').mean()
    controls = plan.loc[plan.control_path.notna(),['cr','control_path']].drop_duplicates('cr')
    full = pd.concat([hourly_cache[r.control_path] for r in controls.itertuples(index=False)]).sort_index()
    assert full.index.is_unique
    full = full.reindex(pd.date_range(full.index.min(),full.index.max(),freq='h'))
    baseline_domain = pd.Series(False,index=full.index)
    for cr in controls.cr:
        baseline_domain |= (full.index>=pd.Timestamp(metadata[cr]['start_utc'])) & (full.index<pd.Timestamp(metadata[cr]['end_utc']))
    filtered,domains = {},{}
    for member,group in plan.groupby('member'):
        selected = group.loc[group.forecast_available]
        domain = pd.Series(False,index=full.index)
        for cr in selected.cr:
            domain |= (full.index>=pd.Timestamp(metadata[cr]['start_utc'])) & (full.index<pd.Timestamp(metadata[cr]['end_utc']))
        domains[member] = domain
        if selected.empty:
            filtered[member] = pd.DataFrame(np.nan,index=full.index,columns=list(SATELLITES))
        else:
            combined = pd.concat([hourly_cache[r.prediction_path] for r in selected.itertuples(index=False)]).sort_index()
            assert combined.index.is_unique
            filtered[member] = combined.reindex(full.index)

    def context_ok(event,known,domain,padding=24):
        times = pd.date_range(event.T_start-pd.Timedelta(hours=padding),event.T_end+pd.Timedelta(hours=padding),freq='h')
        return bool(known.reindex(times,fill_value=False).all() and domain.reindex(times,fill_value=False).all())

    summaries,lineages,event_effects,reference_effects = [],[],[],[]
    for satellite,mission in SATELLITES.items():
        files = sorted(args.observations.glob(f'{mission}_*.parquet'))
        assert len(files)==1,(mission,files)
        plasma = pd.read_parquet(files[0],columns=['V','N_p','T_p'])
        plasma.index = pd.to_datetime(plasma.index,utc=True).tz_localize(None)
        observed_events = pd.read_csv(args.hss/f'{mission}_hss_b1.csv')
        for column in ('T_start','T_end'):
            observed_events[column] = pd.to_datetime(observed_events[column],utc=True).dt.tz_localize(None)
        plasma_known = known_plasma_hours(plasma).reindex(full.index,fill_value=False)
        observed_speed_events = speed_events(plasma.V)
        control = full[satellite]
        observed = plasma.V.resample('h').mean().reindex(full.index)
        _,before_known = b1_fill(control)
        baseline_events = classify_events(speed_events(control),observed_events,observed_speed_events,plasma_known,12)
        baseline_events['event_id'] = satellite+'_'+baseline_events.T_start.dt.strftime('%Y%m%dT%H%M')
        baseline_events['context_complete'] = [context_ok(e,before_known,baseline_domain) for e in baseline_events.itertuples(index=False)]
        baseline_events.to_csv(out/f'baseline-events-{satellite}.csv',index=False)
        common = np.isfinite(control)&np.isfinite(observed)
        for member in filtered:
            common &= np.isfinite(filtered[member][satellite]) & domains[member]
        support = pd.Series(False,index=full.index)
        for r in observed_events.itertuples(index=False):
            support |= full.index.to_series().between(r.T_start-pd.Timedelta(hours=12),r.T_end+pd.Timedelta(hours=12))
        native_cache = {}
        for member,group in plan.groupby('member'):
            after = filtered[member][satellite]
            domain = domains[member]
            if not domain.any():
                summaries.append({'satellite':satellite,'member':member,'outcome':'excluded_or_unpropagated',
                                  'included_blocks':0,'unavailable_blocks':len(group)})
                continue
            _,after_known = b1_fill(after)
            after_events = classify_events(speed_events(after),observed_events,observed_speed_events,plasma_known,12)
            eligible_before = np.array([context_ok(e,before_known,domain) and context_ok(e,after_known,domain)
                                       for e in baseline_events.itertuples(index=False)],dtype=bool)
            eligible_after = np.array([context_ok(e,after_known,domain) and context_ok(e,before_known,domain)
                                      for e in after_events.itertuples(index=False)],dtype=bool)
            paired = np.isfinite(control)&np.isfinite(after)&np.isfinite(observed)&domain
            before_stats = compute_comparison_stats(observed,control,paired)
            after_stats = compute_comparison_stats(observed,after,paired)
            fixed_before = compute_comparison_stats(observed,control,common)
            fixed_after = compute_comparison_stats(observed,after,common)
            false_hours = paired & plasma_known & ~support
            summaries.append({'satellite':satellite,'member':member,'outcome':'evaluated',
                'included_blocks':int(group.forecast_available.sum()),'unavailable_blocks':int((~group.forecast_available).sum()),
                'baseline_events':int(eligible_before.sum()),'filtered_events':int(eligible_after.sum()),
                'baseline_false_alarms':int((eligible_before & baseline_events.status.eq('false_alarm')).sum()),
                'filtered_false_alarms':int((eligible_after & after_events.status.eq('false_alarm')).sum()),
                'baseline_context_exclusions':int((~eligible_before).sum()),'filtered_context_exclusions':int((~eligible_after).sum()),
                'baseline_unmatched_high_hours':int((false_hours & control.gt(400)).sum()),
                'filtered_unmatched_high_hours':int((false_hours & after.gt(400)).sum()),
                'new_unmatched_high_hours':int((false_hours & after.gt(400)&~control.gt(400)).sum()),
                'n_pairs':before_stats['n_samples'],'common_rule_hours':fixed_before['n_samples'],
                'baseline_rmse':before_stats['rmse'],'filtered_rmse':after_stats['rmse'],
                'delta_rmse':after_stats['rmse']-before_stats['rmse'],'delta_r':after_stats['r']-before_stats['r'],
                'fixed_hour_delta_rmse':fixed_after['rmse']-fixed_before['rmse'],
                'fixed_hour_delta_r':fixed_after['r']-fixed_before['r']})
            for n,a in enumerate(after_events.itertuples(index=False)):
                parents = baseline_events.loc[baseline_events.T_start.le(a.T_end)&baseline_events.T_end.ge(a.T_start)]
                lineages.append({'satellite':satellite,'member':member,'T_start':a.T_start,'T_end':a.T_end,
                    'status':a.status,'context_complete':bool(eligible_after[n]),
                    'baseline_parent_ids':'|'.join(parents.event_id),'parent_statuses':'|'.join(sorted(set(parents.status)))})
            for n,b in enumerate(baseline_events.itertuples(index=False)):
                survivors = after_events.loc[after_events.T_start.le(b.T_end+pd.Timedelta(hours=12)) &
                                              after_events.T_end.ge(b.T_start-pd.Timedelta(hours=12))]
                old_matches = observed_events.loc[observed_events.T_start.le(b.T_end+pd.Timedelta(hours=12)) &
                                                  observed_events.T_end.ge(b.T_start-pd.Timedelta(hours=12))]
                retained = any(((old_matches.T_start<=s.T_end+pd.Timedelta(hours=12)) &
                                (old_matches.T_end>=s.T_start-pd.Timedelta(hours=12))).any() for s in survivors.itertuples())
                complete = bool(eligible_before[n])
                event_effects.append({'satellite':satellite,'member':member,'event_id':b.event_id,
                    'baseline_status':b.status,'context_complete':complete,'surviving_intervals':len(survivors),
                    'false_alarm_eliminated':bool(complete and b.status=='false_alarm' and survivors.empty),
                    'matched_event_damaged':bool(complete and b.status=='matched' and not retained)})
            availability = tuple(group.loc[group.forecast_available,'cr'])
            if availability not in native_cache:
                eligible = [context_ok(e,pd.Series(True,index=domain.index),domain,padding=12)
                            for e in observed_events.itertuples(index=False)]
                references = observed_events.loc[eligible].copy()
                native_cache[availability] = references,score_hss_events(references,control)
            references,native_before = native_cache[availability]
            native_after = score_hss_events(references,after)
            for index,event in references.iterrows():
                reference_effects.append({'satellite':satellite,'member':member,'T_start':event.T_start,
                    'baseline_hit':bool(native_before.loc[index,'hit']),'filtered_hit':bool(native_after.loc[index,'hit']),
                    'hit_lost':bool(native_before.loc[index,'hit'] and native_after.loc[index,'miss']),
                    'hit_gained':bool(native_before.loc[index,'miss'] and native_after.loc[index,'hit'])})
        print('Scored',satellite,flush=True)
    pd.DataFrame(summaries).to_csv(out/'scores.csv',index=False)
    pd.DataFrame(lineages).to_csv(out/'event-lineage.csv',index=False)
    pd.DataFrame(event_effects).to_csv(out/'event-effects.csv',index=False)
    pd.DataFrame(reference_effects).to_csv(out/'reference-effects.csv',index=False)


def validate(args):
    out = args.output_dir/'validation'
    out.mkdir(exist_ok=True)
    old = json.loads((args.previous/'selection.json').read_text())
    tasks = {r['frame_key']:r for r in old['tasks'] if r['frame_key'] in FIXED}
    reports = []
    for key in FIXED:
        task = tasks[key]
        started = perf_counter()
        aia,hmi = sunpy.map.Map(task['fits_path']),sunpy.map.Map(task['hmi_path'])
        geometry = area_geometry(aia)
        full,mask,_ = photometric_mask(aia,geometry)
        roi_labels,roi_areas,roi_sizes = component_areas(mask,geometry)
        labels,areas,sizes,overlap_sizes = whole_component_areas(full,geometry)
        baseline = idl_relative_corrected_sphere_area(aia,mask)
        np.testing.assert_allclose(areas.sum(),baseline,rtol=0,atol=1e-10)
        mu,valid = coordinate_fields(aia)
        rollover = reference.verified_hmi_rollover(hmi)
        with warnings.catch_warnings():
            if rollover:
                warnings.filterwarnings('ignore',message=reference.ROLLOVER_WARNING,category=reference.ErfaWarning)
            _,original,original_valid = compute_hmi_input(aia,task['hmi_path'])
            support,_ = reproject_interp((np.isfinite(hmi.data).astype(np.float32),hmi.wcs),aia.wcs,shape_out=aia.data.shape)
            original_valid &= ndimage.binary_erosion(np.flipud(support)>=1-1e-6,structure=np.ones((9,9)))
            optimized,optimized_valid = magnetic_input(aia,hmi,mu,valid)
        np.testing.assert_array_equal(valid,coordinate_fields(aia)[1])
        np.testing.assert_array_equal(original,optimized)
        np.testing.assert_array_equal(original_valid,optimized_valid)
        rules = reference.members()
        image_usable = bool(optimized_valid[np.flipud(geometry['roi'])].mean()>=.9)
        old_rejection = np.zeros((len(rules),len(roi_areas)),dtype=bool)
        for component in range(1,len(roi_areas)):
            values = original[(roi_labels==component) & original_valid].astype(np.float64)
            old_rejection[:,component] = [d['rejected'] and len(values)/roi_sizes[component]>=.9 and image_usable
                                          for d in reference.rejection(values,rules)]
        _,old_retained = retained_areas(roi_areas,old_rejection)
        rejection = np.zeros((len(rules),len(areas)),dtype=bool)
        assessed = 0
        for component in np.flatnonzero(overlap_sizes[1:])+1:
            pixels = labels==component
            values = optimized[pixels & optimized_valid].astype(np.float64)
            first,_ = magnetic_decisions(values,rules)
            second = reference.rejection(values,rules)
            pd.testing.assert_frame_equal(pd.DataFrame(first),pd.DataFrame(second),check_exact=True)
            eligible = len(values)/sizes[component]>=.9 and image_usable
            assessed += int(eligible)
            rejection[:,component] = [r['rejected'] and eligible for r in first]
        _,retained = retained_areas(areas,rejection)
        unique = {}
        for n in range(len(rules)):
            signature = rejection[n].tobytes()
            if signature not in unique:
                retained_mask = mask & ~rejection[n][labels]
                unique[signature] = idl_relative_corrected_sphere_area(aia,retained_mask)
            np.testing.assert_allclose(retained[n],unique[signature],rtol=0,atol=1e-10)
        # Preserve the previous ROI-only reference, then report the intended
        # scientific difference instead of demanding identical new decisions.
        saved = pd.read_parquet(args.previous/'frames'/key/'source-effects.parquet')
        saved = saved.drop_duplicates('member').set_index('member').reindex(rules.member)
        np.testing.assert_allclose(old_retained,saved.cleaned_reconstructed_area_pct,rtol=0,atol=1e-10)
        pd.DataFrame({'member':rules.member,'full_roi_area_pct':baseline,
            'old_roi_only_retained_pct':old_retained,'whole_candidate_retained_pct':retained}).to_csv(out/f'{key}-areas.csv',index=False)
        reports.append({'frame_key':key,'old_roi_components':len(roi_areas)-1,
            'whole_components_touching_roi':int(np.count_nonzero(overlap_sizes[1:])),
            'whole_components_assessed':assessed,'rules':len(rules),
            'radial_field_identical':True,'valid_mask_identical':True,'cached_decisions_equal_direct_reference':True,
            'full_roi_area_difference_pct_points':float(abs(areas.sum()-baseline)),
            'rules_with_changed_retained_area':int((np.abs(retained-old_retained)>1e-10).sum()),
            'maximum_intended_retained_area_change_pct_points':float(np.max(np.abs(retained-old_retained))),
            'seconds':perf_counter()-started})
        print('Validated',reports[-1],flush=True)
    write_json(out/'image-equivalence.json',reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--archive',type=Path,default=ROOT/'Outputs/SW/Archive')
    parser.add_argument('--previous',type=Path,default=ROOT/'Outputs/Filaments/HMI-Ensemble-20261123')
    parser.add_argument('--paths',type=Path,default=ROOT/'Outputs/Artifacts/miracle/Paths.parquet')
    parser.add_argument('--hmi-inventory',type=Path,default=ROOT/'Outputs/HMI/Full-Disk-2010-2025-20261119/results/per-image.parquet')
    parser.add_argument('--observations',type=Path,default=ROOT/'Data/CDAWeb Validation/merged')
    parser.add_argument('--hss',type=Path,default=ROOT/'Outputs/HSS List')
    parser.add_argument('--read-failures',type=Path,help='Independently confirmed, SHA-256-bound FITS failures')
    parser.add_argument('--cr',type=int,nargs='+')
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--image-workers',type=int,default=48)
    parser.add_argument('--propagation-workers',type=int,default=24)
    parser.add_argument('--stage',choices=['select','validate','images','inputs','qc','propagate','score','all'],default='all')
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    assert 1<=args.image_workers<=48 and 1<=args.propagation_workers<=48
    files = [Path(__file__),ROOT/'Scripts/Make/CH_Areas.py',ROOT/'Library/Filaments.py',
        ROOT/'Library/SW/Inputs.py',ROOT/'Library/SW/Ballistic.py',ROOT/'Library/SW/Stats.py',
        ROOT/'Library/SW/Visualization.py',ROOT/'Scripts/Make/Filament_HMI_Ensemble.py',
        args.paths,args.hmi_inventory,args.previous/'selection.json',args.previous/'selected-events.csv']
    files += [ROOT/p for p in ('Library/SW/Config.py','Library/SW/Coords.py','Library/SW/Constants.py',
        'Library/SW/CH_SW_Model.py','Models/CH_SW_Correspondence/Shugay.py',
        'Models/CH_SW_Correspondence/Shugay_Slow_SW.py','Scripts/Make/SW_False_Alarms.py',
        'Scripts/Make/Filament_HMI_Pilot.py','Tests/test_filament_hmi_paired.py')]
    if args.read_failures is not None:
        files += [args.read_failures,ROOT/'Scripts/Make/Probe_FITS_Reads.py']
    blocks = json.loads((args.previous/'selection.json').read_text())['crs']
    for block in blocks:
        if args.cr is None or block['cr'] in args.cr:
            files += [args.archive/block['directory']/name for name in ('manifest.json','inputs.parquet','series.parquet')]
    for mission in SATELLITES.values():
        observations = sorted(args.observations.glob(f'{mission}_*.parquet'))
        assert len(observations)==1,(mission,observations)
        files += observations+[args.hss/f'{mission}_hss_b1.csv']
    settings = {'cr':args.cr,'pilot':args.pilot,'measurement_version':MEASUREMENT_VERSION,
                'hashes':{str(p):reference.sha256(p) for p in files}}
    fingerprint = args.output_dir/'fingerprint.json'
    if fingerprint.exists():
        assert json.loads(fingerprint.read_text())==settings,'Changed inputs/code: choose a new output directory'
    else:
        write_json(fingerprint,settings)
    stages = [('select',select),('validate',validate),('images',collect),('inputs',prepare),
              ('qc',temporal_qc),('propagate',propagate),('score',score)]
    for name,function in stages:
        marker = args.output_dir/f'{name.upper()}_COMPLETE'
        if args.stage in (name,'all') and not marker.exists():
            print('STAGE',name,flush=True)
            function(args)
            marker.write_text('complete\n')
    if args.stage=='all':
        (args.output_dir/'COMPLETE').write_text('complete\n')


if __name__=='__main__':
    main()
