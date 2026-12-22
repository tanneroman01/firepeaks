# Post Fire Peak Flow Identification, Storm Pairing, and Attribution

A pipeline for post-fire peak flow identification, storm pairing, and attribution with useful features for modelling. 

This pipeline builds tabular data for post-fire flood modelling: one row per peak flow at a gaged, burned watershed, over the gage's whole record, paired with the storm that caused it and attributed with features describing precipitation, watershed, climate, burn and vegetation. Each peak is labelled by the preceding fire (`phase`: pre / post / late). See the modelling parent project at: ____

**Status (2026-12-21): under construction** 
Functional, but some slated changes yet to be implemented. Feel free to fork and adapt (or contribute!)

## Setup 
**1. Clone the repository** 
```bash
git clone ____LINK____
cd ____name____
```
**2. Create and activate the needed conda environment (yaml file is in the repo)**
```bash
conda create -n _____ python = ???
conda activate 
conda install -r environmental.yaml 
``` 
**Authenticate with Google Earth Engine**

Head to config.yaml and enter a GEE project ID then run
```bash
earthengine authenticate
```


## Pipeline Process

```mermaid
flowchart TD
    subgraph EXT["Inputs"]
        NWIS[("NWIS<br/>15-min flow + annual peaks")]
        FIRE[("MTBS / NIFC<br/>fire perimeters")]
        BAS[("NLDI<br/>basin polygons")]
        AORC[("AORC<br/>hourly precip, S3 zarr")]
        EE[("Earth Engine<br/>PRISM, MODIS, Landsat, DEM")]
        NHD[("NHDPlus V2<br/>flowlines + attributes")]
    end

    subgraph INP["scripts/001_build_inputs.py — run once (firepeaks/inputs/)"]
        I000["candidates<br/>western gages, NLDI basins,<br/>wildfires burning >= 5%"]
        IGEO["geometry<br/>holes, area vs NWIS, corrections"]
        I001["flow_catalog + unaltered<br/>15-min record, disturbance screen"]
        IPULL["flow_pull<br/>15-min flow + annual peaks"]
        I002["aorc<br/>per-cell AORC to parquet"]
    end

    SITES[/"outputs/01_sites<br/>(study_set step)"/]

    subgraph PIPE["scripts/ "]
        S01["01_sites.py<br/>basins, gage-fire pairs,<br/>post-fire search periods"]
        S02["02_peaks.py<br/>pre-fire POT threshold,<br/>post-fire peaks"]
        S03["03_precip.py<br/>basin precip series"]
        S04["04_windows.py<br/>Tc + rise start =<br/>storm search window"]
        S05["05_metrics.py<br/>storm metrics"]
        S06["06_build_features.py<br/>static, climate, burn, veg"]
    end

    TABLE[/"final event table<br/>to modelling"/]

    BAS & FIRE --> I000
    NWIS --> I000
    I000 --> IGEO --> I001 --> IPULL --> SITES
    NWIS --> IPULL
    AORC --> I002

    SITES --> S01 --> S02 --> S04
    NWIS --> S02
    I002 --> S03 --> S04 --> S05
    S03 --> S05
    S05 --> S06
    EE & NHD --> S06
    S01 --> S06
    S06 --> TABLE

    classDef inputs fill:#d8f0d8,stroke:#3a7d3a,color:#000
    classDef draft fill:#fff2cc,stroke:#b8860b,color:#000
    classDef stub fill:#f8d7da,stroke:#a33,color:#000
    class I000,IGEO,I001,IPULL,S01 inputs
    class I002,S02,S06 draft
    class S03,S04,S05 stub
```
## Study basins (input steps)

`python scripts/001_build_inputs.py [steps]` runs the switched-on steps in `config/default.yaml` (`inputs.run`), in
the order candidates -> geometry -> flow_catalog -> unaltered -> flow_pull -> study_set. A basin-fire pair must pass
every screen; filter thresholds live in `config/default.yaml`.

| Step | Screen | Threshold |
|---|---|---|
| candidates | NWIS gages with 15-min (IV) discharge, 11 western states (can add more states to config.yaml), NLDI basin | - |
| | a wildfire (MTBS `Wildfire`; NIFC `WF` from 2024-01-01, NIFC copies of MTBS fires dropped) occuring in the basin | >= 5% |
| geometry | interior holes in basin polygon | filled |
| | NLDI polygon area vs NWIS drainage area (GAGES-II polygons exempt) | within 25% |
| | manual fixes, one row each: `config/basin_corrections.csv` | drop / use GAGES-II polygon |
| flow_catalog | basin area | <= 1,000 km2 |
| | 15-min record before ignition (from 1980, at most 20 years back) | >= 5 years |
| | 15-min record within the 3-year post-fire window | >= 1 year |
| unaltered | total NID max storage, dams completed by the end of the post-fire window, as depth over the basin | <= 21.2 mm |
| | Annual NLCD mean impervious cover, fire year | < 5% |
| | Annual NLCD developed (classes 22-24), fire year | < 10% |
| | NHDPlus V2 canal/ditch + pipeline share of flowline length | < 2% |
| flow_pull | days with 15-min data before ignition / share of post-fire days with data | >= 5 years / >= 50% |

Nested basins are kept (`contains` in `pairs_unaltered.csv`)  `python scripts/001_maps.py` writes the basin shapefiles, physiography, the trace of the 162 GAGES-II
model gages and the figures to `outputs/maps/`.

## Temporal scope (`config/default.yaml` `events:`)

`events.scope: whole_record` searches every peak over each study gage's 15-min record from
1980. `firepeaks/events.py` labels each peak by the most recent fire
burning >= 5 % of the basin:

| phase | time since fire | flood threshold | modelled | fire features |
|---|---|---|---|---|
| `pre` | no fire | sets it | yes, unburned | 0 burned shares, blank clocks |
| `post` | 0-3 years | no | yes | that fire's |
| `recovering` | 3-10 years | no | no (`excluded = "recovering"`) | - |
| `recovered` | >= 10 years | sets it | yes, unburned | 0 burned shares, blank clocks |

- **One flow threshold per gage**, set on its pre-fire and recovered flow. Gages with < 5 such years get none (frequent
  repeat fires are out of scope).
- **Repeat-fires** stay as flags on `post` peaks: `fire_excluded`, `n_fires_window`, `kept_fire_id`.
- **Snow** (`snow.rule: no_snow`): no event with snow in the basin reaches the table. Cover >= 5 % or Daymet SWE >= 1 mm
  in the 7 days around the peak (`02`) or before the storm (`06`) excludes it, and so does missing snow data.

Whole-record outputs go to `outputs/0X_..._whole_record/`; `scope: post_fire` reruns the original per-pair search into
the unsuffixed folders. 

## Layout 

The core modules live in firepeaks/, these modules are importable and used extensively in the scripts/, which is the actual pipeline that can be run-end to end. 

### Steps in scripts/ 
run_all.py 
- orchestrator to run the whole pipeline end to end in order. If input steps have already been run, use the optional arg --skip-inputs. E.g. python run_all.py --skip-inputs

001_build_inputs.py
- runs the inputs steps in 'firepeaks/inputs/' Can call step names as args in the python command, or with no step names runs the steps switched on inder inputs.run in the config/ 
- --list prints the plan and exists (useful for getting an ida of runtime)
- before running, ensure you have enough disk space for thousands of gage years of cached flow and precip data
- WARNING: many steps are long and rate limited by the live service data is being pulled from. Get functions use exponential backoff, feel free to try and throttle! 

02_peaks.py 
- detects every peak on each gage's cached 15 min record
- uses a POT threshold per gage, set on its unburned record (pre-fire, plus everyrhing >= 10yr after a fire) and declusters to independent peaks (>= 12 hr apart, with a trough between)
- labels each peak with the preceding fire
- adds NWIS annual peaks that the 15 min record is missing (e.g. data gap or NWIS peak is larger) 
- flags invalid peaks: 'excluded' = recovering, snow, minorcrest, superseded NWIS
- writes parquet files (don't worry, its not lossy!)

03_precip.py 
- summarises the per-cell AORC cache into hourly basin series per gage and year. See the script docstring for info on different aggregations 
- safe to run at the same time as the AORC pull (in the interest of time this is probably the best strategy)


04_windows.py 
- window [rise onset R - Tc_Kirpich - 2 h, peak], trimmed to the burst: first to last hour with basin-mean AORC
  >= 0.25 mm/h 

  

05_metrics.py 
- within each events window, compute every temporal metric under every aggregation, then the spatial metrics 
- output the metrics w/ suffixes defining the aggregation method 

06_percentiles.py 
- calculate the percentile features with the long-term aggregation 

