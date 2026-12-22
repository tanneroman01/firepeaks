# Event-table features

This file describes every column the pipeline produces as a model feature or target. For each one it gives the definition, the reason the feature exists, and the data it is built from. It describes the code as it stood on 2026-12-17: `firepeaks/feature_builders/`, `firepeaks/aggregate.py`, the input steps in `firepeaks/inputs/`, and the thresholds in `config/default.yaml`. The reference table is `outputs/final_event_table_whole_record/event_table_20261215-000207.parquet`: 8,068 events at 203 basins (4,529 pre-fire, 2,184 post-fire, 1,355 recovered). Where this file and a docstring disagree, the code is the authority, and this file should be corrected.

Each row of the table is one flood peak at a gaged basin. The peak is found from the hydrograph alone (02_peaks). The rain that caused it is then located by counting back from the start of the flow rise, and the window is trimmed to the wet hours (04_windows). Every storm feature below is measured over that trimmed window, called the burst. Its first and last hour-ending AORC stamps are `burst_start` and `burst_end`. Event-dated features are anchored on `burst_start`, not on the peak, because the burst is when the basin received the water.

Each event carries a `phase`. A `pre` event has no earlier fire that burned at least 5 % of the basin. A `post` event falls within 3 years of such a fire. A `recovered` event falls 10 or more years after the most recent one. Events 3 to 10 years after a fire are `recovering` and never reach the table. Fire and vegetation features exist only for `post` events. For `pre` and `recovered` events, every burned-area share is set to 0, because a basin with no burned area is a measurement, not a gap. The fire clocks, the severity means and the vegetation features are left empty (NaN), because there is no fire to count from and no burned region to average over.

Basin features are computed on the basin polygon the study set uses. That is the NLDI polygon, with holes filled and checked against the NWIS drainage area, or the GAGES-II polygon for the five basins listed in `config/basin_corrections.csv`. Basin caches are keyed on a hash of the geometry, so a re-delineated basin gets new values instead of inheriting the old ones. Areas, lengths and buffers are measured in CONUS Albers (EPSG:5070). Raster statistics are computed in each product's native grid.

The definitions follow one principle, set on 2026-12-14: a feature should be the most sound measure of the basin, storm or fire property it stands for. Matching GAGES-II or the published columns is not a goal. The "was / now / why" record of every redefinition is `../lab/experiments/feature-redefinitions/README.md`. The older `../lab/shared/FEATURE_DEFINITIONS.md` documents the lab's builders for the published 162-basin table and its validation against that table. It is a useful history, but it does not describe this pipeline.

The table also carries columns that are not features. They record how each event was found, or check data quality:

- Peak and window bookkeeping: `event_id`, `source`, `window_method`, `rise_*`, `tc_h`, `win_*`, `burst_*`, `flag`, `rain_out_share`, `n_bursts`, `burst_mm`.
- Data-quality checks: `StormMissingCellHours`, `D1_cells_frac`, `sev_valid_frac`, `soil_cover`, `cat_cover`, `n_cat`, `climate_years`, `ppet_days`, `riparian_src`, `burn_date_src`.
- Fire attribution: `phase`, `fire_id`, `ig_date`, `fire_burned_pct`, `fire_excluded`, `n_fires_window`, `n_fires_recovery`, `kept_fire_id`, `last_fire_id`, `days_since_last_fire`, `fire_history_known`.
- Flags: `regulated`, which marks NWIS peak codes 5 or 6 in that water year.
- Snow diagnostics: `snow_frac`, `swe_max_mm`, `swe_loss_mm`.

They are useful for subsetting and for checking results, and should not be used as predictors.

## PeakArea

`PeakArea` is the target. It is the peak discharge divided by the basin area, in m³/s/km², and the model is trained on its natural log. Peak discharge comes from `peak_cfs` and is converted to `Q_cms` by multiplying by 0.0283168. The area is the area of the basin polygon in EPSG:5070, the same value as `DRAIN_SQKM`.

Dividing by area removes the first-order effect of basin size. That lets one model compare a 20 km² headwater basin with a 900 km² river, and leaves the remaining variation for the storm, the basin and the fire to explain.

Most peaks are maxima of the USGS 15-minute instantaneous discharge record (`source` = `iv`). They are found by the independence rule in 02_peaks: peaks at least 12 h apart, with flow falling below 75 % of the smaller peak between them. They must also exceed the gage's peaks-over-threshold level, the flow that independent peaks exceed five times a year on the gage's unburned record. A smaller set (`nwis_peak`) are NWIS annual peaks that the 15-minute record missed, because the gage failed during the flood or the peak was measured indirectly. A third set (`literature`) are reported floods at ungaged sites, entered as reported. The last two have a date but often no hydrograph, so their storm windows are found differently (see `StormDuration_h`).

## StormTotalPrecip_mm

`StormTotalPrecip_mm` is the storm depth, in millimetres. It is the depth of the burst summed over its hours, averaged over the storm footprint. The footprint is the set of AORC cells that received at least 0.1 mm in at least one burst hour. Each footprint cell is weighted by the share of the cell that lies inside the basin.

Storm depth is the volume of water delivered to the basin, the first-order control on how large a flood can be. In the published model the storm features carried most of the importance, so an error in how the storm is cut from the rain record passes straight into predictions. That is why the burst is defined from the flood it produced, not from a rule about when rain events start and stop.

The data are NOAA AORC v1.1: hourly, about 1 km, read from the public S3 store `noaa-nws-aorc-v1-1-1km` by the `aorc` input step and cached per basin as cell-by-hour tables. Values above 125 mm/h are treated as errors and set to missing. AORC stamps are hour-ending: the 05:00 stamp holds rain that fell between 04:00 and 05:00.

The footprint rule matters less than it sounds. On the reference table the footprint covers a median of 100 % of the basin, and 99 % on average, so for nearly every event this is the basin mean.

## StormPeakInt_mmh

`StormPeakInt_mmh` is the peak hourly intensity (MI60), in mm/h. For each burst hour, it takes the depth in the wettest AORC cell among the cells that lie at least half inside the basin, and keeps the largest of those hourly maxima. A basin smaller than one cell falls back to its most-inside cell.

Intensity, not depth, controls infiltration-excess runoff, the dominant mechanism on burned hillslopes. The watershed-maximum definition follows the published RREDI features (Canham and Lane 2026). The cells that are mostly outside the basin are excluded so that a storm next to the basin cannot set its intensity.

There is a known weakness, which the user noted on 2026-12-14 and which is waiting on a test. Because this is the maximum over cells, it grows with basin size: a large basin has more cells, so it is more likely to contain an intense one. A footprint-mean or basin-mean MI60 is to be compared before the definition changes. The source is AORC, as for storm depth.

## StormDuration_h

`StormDuration_h` is the length of the burst in hours, from its first wet hour to its last wet hour inclusive. Dry hours inside the burst are counted. `wet_hours` counts only the hours that pass the wet test, and `max_dry_run_h` gives the longest dry stretch inside the burst. Together they say how intermittent the storm was.

Duration separates a short convective cell from a long frontal storm of the same depth. The burst itself is found as follows:

1. **Rise onset R.** Find the last trough within 120 hours before the peak, then the lowest flow after it. R is the hour before the first hour in which flow rises by more than 1 % of the peak for two consecutive hours, or by more than 5 % of the peak's height above that low flow in a single hour. The test runs on the hourly maximum of the 15-minute flow.
2. **Window start.** The window starts one Kirpich time of concentration plus 2 hours before R, and ends at the peak.
3. **Trim.** The window is trimmed to its first and last hour in which the basin-mean AORC depth is at least 0.25 mm.

These choices were calibrated against 90 hand-labelled bursts at 10 gages (`../lab/experiments/storm-window/README.md`):

- Rain starts about one Kirpich Tc before the flow rises. The fitted multiplier was 1.02.
- Anchoring on R instead of the peak roughly halves the error in the start time.
- The extra 2 hours remove a median 1.1-hour late bias.
- The basin-mean 0.25 mm test won at every gage held out in leave-one-gage-out tests. The mean start error was 4.3 h, with 53 % of bursts within 1 h of the labelled start.

For peaks with only a date (NWIS annual peaks and literature floods), there is no rise onset. The window then runs from local midnight of the peak day, minus 12 hours, one Tc and 2 hours, to the end of that day, or to the peak itself when NWIS reports a time. Within that window, the wet hours are split into bursts wherever 3 or more dry hours separate them, and the burst with the most basin-mean rain is taken as the storm.

## StormMeanInt_mmh

`StormMeanInt_mmh` is the mean intensity, the storm depth divided by the burst duration, in mm/h. Because dry hours inside the burst count toward the duration, a storm that stops and starts reads as less intense than a continuous one of the same depth. That is the intended behaviour: the basin had those hours to drain.

It is the average rate at which the basin was loaded, the companion to the peak rate. It is built from AORC, through the two features it divides.

## StormFootprintFrac

`StormFootprintFrac` is the share of the basin covered by the storm footprint, defined as for storm depth: cells with at least 0.1 mm in at least one burst hour, weighted by their share inside the basin. It replaces the published `rainedPercent` (the share of basin cells that received rain).

It is meant to show storms that wet only part of the basin. On this table it is nearly always 1, because a burst of several hours almost always puts 0.1 mm somewhere on every cell. It is therefore close to uninformative, and `CoefVar` is the better measure of partial coverage. The source is AORC.

## AntecedentPrecip_mm

`AntecedentPrecip_mm` is the basin-mean AORC depth summed over the 6 days before the burst's first hour, in millimetres. Every basin cell is weighted by its share inside the basin.

Rain in the preceding days wets the soil and fills storage, so the same storm produces more runoff. Until 2026-12-14 this feature was averaged over the coming storm's footprint. It was changed to the whole basin because antecedent wetness is a state of the basin, and the footprint is defined by where the next storm happens to fall.

The 6-day span follows RREDI. The RREDI version, however, summed whole storms that started in the prior 6 days, while this is a plain total. `PPET_90` carries the longer, seasonal memory of wetness. The source is AORC.

## CoefVar

`CoefVar` is the coefficient of variation of burst depth across the basin's AORC cells. It is computed over every basin cell, wet or dry, with each cell weighted by its share inside the basin: the area-weighted standard deviation of the cell depths divided by their area-weighted mean. A value of 0 means a uniform storm; larger values mean the rain was concentrated in part of the basin.

Spatial concentration changes the flood a given basin-mean depth produces. A storm that dumps everything on one sub-basin behaves differently from the same volume spread evenly. Dry cells are included on purpose, a decision made on 2026-12-09: a storm that misses half the basin is non-uniform over the basin, and excluding the dry half would hide that. The source is AORC.

## D1

`D1` is the storm's position along the drainage network: Zoccatelli et al.'s (2011) δ₁. It is the rain-weighted mean flow distance to the outlet divided by the area-weighted mean flow distance:

`D1 = (Σ w·P·d / Σ w·P) / (Σ w·d / Σ w)`

Here `w` is a cell's share inside the basin, `P` its burst depth and `d` its mean flow distance to the outlet. Values below 1 mean the rain fell nearer the outlet than the basin's average point. Values above 1 mean it fell toward the headwaters.

Rain near the outlet arrives quickly and stacks onto a sharper peak; rain in the headwaters is attenuated on the way down. That makes D1 a direct, physically defined description of storm placement.

The distance is the flow distance along the network, not straight-line distance. The published column used Euclidean distance, which this replaced on 2026-12-14. The `flowdist` input step computes it:

1. A 30 m 3DEP DEM is conditioned with pysheds.
2. D8 flow directions are traced to the highest-accumulation pixel inside the polygon.
3. Each AORC cell gets the mean path length of its in-basin pixels.

Cells none of whose pixels drain to the outlet are left out, and `D1_cells_frac` records the share kept. On the reference table D1 has a median of 1.03.

## rain_frac, rain_mm, snowfall_mm, rain_area_frac, t_storm_c

These split the storm's precipitation into rain and snow using AORC 2 m air temperature. For each cell-hour, the hour's temperature is the mean of the temperatures at its two ends. The rain share of the hour's precipitation then rises linearly from 0 at 0 °C to 1 at 2 °C: half rain at 1 °C, over a 2 °C ramp. The 1 °C midpoint is close to the Northern Hemisphere mean reported by Jennings et al. (2018).

- `rain_mm` and `snowfall_mm` are the two parts of the footprint-mean storm depth.
- `rain_frac` is rain over total.
- `rain_area_frac` is the share of the footprint where most of the storm fell as rain, a proxy for where the snowline sat.
- `t_storm_c` is the precipitation-weighted storm temperature.

They were built so the model could tell rain on snow, which adds meltwater, from a storm that snowed on the upper basin and held water back. Since the 2026-12-14 decision to exclude every event with snow in the basin, they matter much less. On the reference table `rain_frac` has a median of 1.0, and only 5 % of events fall below 0.9. They remain useful as a check and for a future model that admits snow. `SNOW_PCT_PRECIP` uses the same ramp, so the climatology and the storm use one partition. The source is AORC v1.1 `TMP_2maboveground`, pulled by the `aorc` input step alongside precipitation.

## snow_pre_frac, snow_pre_max, swe_pre_mm

These describe the snowpack before the storm:

- `snow_pre_frac` is the snow-covered share of the basin on the day before the storm's first day.
- `snow_pre_max` is the maximum share over the 7 days before that day.
- `swe_pre_mm` is the Daymet basin-mean snow water equivalent on the day before.
- `snow_pre_src` and `snow_pre_age_d` record whether the cover value came from MODIS or Daymet, and how many cloudy days it was carried across.

Their main job is no longer to be features but to enforce the snow rule. An event is removed in 06 if `snow_pre_max` is at least 0.05 or `swe_pre_mm` is at least 1 mm, or if neither has data. The same thresholds were already applied over the 7 days up to the peak in 02. Every event in the table is therefore nearly snow-free by construction: on the reference table `snow_pre_max` has a median of 0. These columns should not be used as predictors in the current scope.

The daily cover comes from the `snow` input step. MODIS MOD10A1 (collection 6.1, Terra, 500 m, from 2000-02-24) is used where at least 60 % of the basin's pixels are clear. A pixel counts as snow at NDSI ≥ 0.10. The value is carried across at most 8 cloudy days. Daymet V4 SWE (1 km) fills the remaining days and all days before 2000, with a pixel counted as snow at SWE ≥ 1 mm.

## PPET_90

`PPET_90` is the ratio of gridMET precipitation to gridMET ASCE grass-reference evapotranspiration, both basin means, summed over the 90 days that end the day before the burst's local day.

It measures how wet the basin has been over the preceding season, the slow state that a 6-day antecedent total misses. In the lab's tests on the published table, adding event season and `PPET_90` raised fire-cluster R² by 0.034 ± 0.029 (34 of 40 splits). It also explained most of the apparent days-since-fire pattern: peaks are small in the first months after a summer fire because the basin is dry, not because it has recovered. Any time- or recovery-like feature should be tested with `PPET_90` present.

The window ends the day before the storm so the storm's own rain is excluded. It is not clipped at ignition, because wetness does not reset when a fire starts and pre-fire events have no ignition. Data are gridMET daily `pr` and `eto` (4 km), cached by the `climate` input step for the years each basin's events need. `ppet_days` records how many days had data.

## ev_sin, ev_cos

`ev_sin` and `ev_cos` give the event's season as the sine and cosine of 2π × day-of-year / 365.25, where the day of year is that of `burst_start` in local standard time. Local standard time is UTC shifted by round(longitude / 15) hours.

Season stands in for everything that cycles through the year and is not otherwise measured: storm type, evapotranspiration, vegetation phenology, frozen ground. The sine and cosine pair keeps 31 December next to 1 January, which a raw day number would not. These replace the published `SeasonFlag`, which needed a hand-assigned season per basin. They come from the burst time alone.

## AvgMonthly_Precip_cm, AvgMonthly_temp_DegC

These are the basin-mean PRISM 1991–2020 normal precipitation (cm) and mean temperature (°C) for the calendar month of `burst_start`, in local standard time.

They give the climate the event sits in: whether this is a basin's wet month or an anomalous storm in its dry month, and whether the month is warm or cold. Data are the PRISM `Norm91m` monthly normals at 800 m: the current release's `2020MM` images, read through Earth Engine by the `climate` input step and averaged over the basin polygon.

## PPTAVG_BASIN

`PPTAVG_BASIN` is mean annual precipitation, in cm: the sum of the twelve PRISM 1991–2020 monthly normals, averaged over the basin.

Wet basins carry deeper soils, denser vegetation and larger channels, all of which set the scale of the flood response. In the lab's ablation of the published 16 features, the five climate normals were the one group whose removal was destructive.

The published column used the 1971–2000 normals (GAGES-II). The 1991–2020 normal is the climate that the events from 1984 onward, and the users of a prediction tool, actually see. Data come from PRISM `Norm91m` through Earth Engine.

## PRECIP_SEAS_IND

`PRECIP_SEAS_IND` is Markham's (1970) precipitation seasonality index. Each month's normal precipitation is a vector at an angle of 30° × the month number, and the index is the length of the vector sum divided by annual precipitation. 0 means rain is spread evenly through the year; 1 means it all falls in one month.

It separates the Mediterranean climates of the Pacific coast, with winter-concentrated rain, from monsoon-influenced basins and from evenly wet ones. Those regimes differ in when basins are wet and in which storm types dominate. Data are the same PRISM normals as `PPTAVG_BASIN`.

## SNOW_PCT_PRECIP

`SNOW_PCT_PRECIP` is the share of 1991–2020 precipitation that fell as snow, in %. Each day's Daymet V4 basin-mean precipitation is split by that day's mean air temperature ((tmax + tmin) / 2), using the same 0–2 °C ramp as the storm rain/snow split. Total snow is then divided by total precipitation.

It places the basin on the gradient from rain-dominated to snow-dominated hydrology. Even with snow events excluded, that gradient affects soils, vegetation, channel form and the seasons in which rain floods occur.

It replaced the McCabe and Wolock monthly water-balance estimate for 1901–2000 used by GAGES-II. It is now daily, recent, and on the same phase rule as the storm features. Data are Daymet V4 daily `prcp`, `tmax` and `tmin` (1 km) through Earth Engine, from the `climate` input step.

## RH_BASIN

`RH_BASIN` is mean daily relative humidity for 1991–2020, in %: gridMET's (rmin + rmax) / 2, averaged over days and over the basin.

Humidity separates the arid interior from coastal and mountain basins at a given precipitation. It relates to evaporative demand and to how fast soils dry between storms. It replaced the PRISM 1961–1990 value. Monthly relative humidity computed from mean temperature and mean dew point is biased, so a daily humidity product was preferred. Data are gridMET `rmin` and `rmax` (4 km) through Earth Engine.

## PET

`PET` is mean annual ASCE grass-reference evapotranspiration for 1991–2020, in mm, from gridMET's Penman–Monteith `eto`.

It is the energy side of the basin's water balance. Together with `PPTAVG_BASIN` it says whether a basin is water- or energy-limited. It replaced Hamon PET, which uses temperature only, on 1971–2000 PRISM. Using gridMET also makes it the same evapotranspiration as the denominator of `PPET_90`. Data are gridMET (4 km) through Earth Engine.

## WD_BASIN

`WD_BASIN` is the mean annual number of days with at least 1 mm of precipitation, 1991–2020, from Daymet V4.

At a given annual total, a basin with many wet days receives frequent light rain, while one with few wet days receives rare heavy storms. That difference shapes soils, vegetation and flood-producing storms. The 1 mm threshold is the ETCCDI R1mm index; it is robust to the drizzle that gridded products spread over many days. The feature replaced the PRISM 1961–1990 count. Data are Daymet daily `prcp` through Earth Engine.

## DRAIN_SQKM

`DRAIN_SQKM` is the area of the basin polygon in km², measured in EPSG:5070.

Area sets the scale of everything else: how long water takes to reach the outlet, how much a storm is averaged over the basin, and how many tributary peaks combine. It is also the normaliser of the target, so the model still uses it to explain the remaining dependence of unit-area peak flow on size.

The published column was a GAGES-II lookup. Here it is the area of the polygon actually used for every other feature, so all the features describe the same basin. The geometry step checks the polygon against the NWIS reported drainage area and drops it if they differ by more than 25 %. The polygon comes from NLDI, with five GAGES-II replacements.

## BAS_ELONGATION

`BAS_ELONGATION` is Schumm's (1956) elongation ratio: the diameter of a circle with the basin's area, divided by the basin length. Basin length is the straight-line distance from the outlet to the farthest point on the divide. A value of 1 is round; smaller values are elongated.

Basin shape controls how tributary contributions arrive at the outlet. A round basin brings them in together and peaks sharply; an elongated one spreads them out. It replaced `BAS_COMPACTNESS` (area / perimeter²) because a perimeter depends on how finely the outline is drawn. For the same 146 basins delineated two ways (GAGES-II and NLDI), compactness differed by a factor of 1.71, while elongation differed by 1.002. It is computed from the polygon alone.

## ELEV_MEAN_M_BASIN, ELEV_MAX_M_BASIN, ELEV_SITE_M

These are the basin's mean and highest elevation, and the elevation of the outlet, in metres. `ELEV_SITE_M` is the lowest DEM value within 100 m of the outlet and inside the basin, because a single DEM cell at the gage coordinate can sit on a bank or a bridge deck.

Elevation is a proxy for climate, snow, vegetation type and soil depth. The difference between the maximum and the outlet is the basin's relief.

Data are the USGS 3DEP 1/3 arc-second DEM (about 10 m), read in its own geographic grid through Earth Engine by the `statics` input step, with no resampling. The GAGES-II recipe averaged the DEM to 100 m, which flattens hillslopes.

## RRMEAN

`RRMEAN` is the relief ratio, (mean − minimum elevation) / (maximum − minimum elevation). It describes the shape of the basin's hypsometric curve. A high value means most of the area sits high above the outlet, as in a plateau dissected near its mouth. A low value means most of the area is low, with a few high peaks.

It adds information about where the basin's area sits in elevation that the mean and maximum alone do not give. The data are 3DEP 10 m, as above.

## SLOPE_PCT

`SLOPE_PCT` is the mean of per-pixel slope across the basin, in percent (100 × tan of the slope angle), computed on the 3DEP 10 m DEM in its native grid.

Steep hillslopes route water faster and, after a fire, deliver more sediment and debris. Slope is one of the strongest physical controls on post-fire response. The native-grid calculation matters: averaging the DEM to 100 m first, as the GAGES-II recipe did, lowered mean slope by about 8 percentage points (27 %) on the test basins, because slope is a hillslope property that coarse grids smooth away. The source is 3DEP 10 m through Earth Engine.

## ASPECT_NORTHNESS, ASPECT_EASTNESS

These are the cosine and sine of the basin's circular mean aspect. The mean aspect is the angle given by atan2 of the mean sine and mean cosine of pixel aspect. Aspect is computed in the DEM's geographic grid, so it is measured from true north.

Aspect controls solar input. South-facing slopes in the West are drier, more sparsely vegetated, burn differently and lose snow earlier. A pair of sine and cosine values avoids the break between 359° and 0°.

An earlier lab version applied a grid-convergence "correction" that actually added an error of about 9° in the western part of the domain. Earth Engine already reports aspect from true north, so that step is gone. The source is 3DEP 10 m.

## STREAMS_KM_SQ_KM

`STREAMS_KM_SQ_KM` is the stream density: km of natural channel per km² of basin. It counts NHDPlus V2 network and non-network flowlines of feature type StreamRiver, ArtificialPath (flow paths through lakes and wide rivers) and Connector, clipped to the polygon. `streams_all_km_sq_km` keeps the GAGES-II definition, every flowline, as a check.

Drainage density sets how far water travels over hillslopes before it reaches a channel, and so how quickly a basin responds. Canals, ditches, pipelines, underground conduits and coastline are excluded because they are not drainage network. In a test area near Phoenix, 734 of 3,242 flowline km were canals. NHDPlus V2 flowlines come from the USGS NHGF feature service (`api.water.usgs.gov/fabric/pygeoapi`), which replaced the retired WMA GeoServer.

## STRAHLER_MAX

`STRAHLER_MAX` is the highest Strahler stream order among the NHDPlus V2 network flowlines in the basin.

Stream order is a compact description of network size and branching, and it tracks how much the main channel integrates the basin. It is coarse, but cheap and nationally consistent. The source is the NHDPlus V2 `streamorde` attribute, through NHGF.

## MAINSTEM_SINUOUSITY

This is the sinuosity of the main channel: the length of the mainstem divided by the straight-line distance between its head and the outlet. The mainstem is the NHDPlus level path of the network flowline with the largest drainage area, considering only flowlines with at least half their length inside the basin. The half-length rule stops a polygon that overlaps the reach below the gage from selecting a downstream river.

The column name is misspelled in the code: it should be `MAINSTEM_SINUOSITY`. Renaming is waiting until the whole table is built.

A sinuous mainstem is long and gentle relative to the basin, which slows and attenuates the flood wave; a straight one passes it quickly. The source is NHDPlus V2 through NHGF.

## riparian_area_per

`riparian_area_per` is the percentage of the basin within 100 m of a stream channel. NHDPlus V2 flowlines (network and non-network) are merged into one shape before buffering, so the buffers overlap only once at confluences. Where NHDPlus maps no channel inside the basin, channels are taken instead as 3DEP 10 m cells draining at least 1 km², with the same buffer. `riparian_src` records which source was used.

The riparian zone is where saturation-excess runoff starts and where post-fire sediment and debris first reach the channel. A basin with a large riparian share connects more of its area quickly to the outlet. In the lab, this feature was weaker than the published version but was kept in the best feature set. The sources are NHDPlus V2 through NHGF, with the 3DEP DEM conditioned by pysheds where needed.

## SAND_PCT_0_30, SILT_PCT_0_30, CLAY_PCT_0_30

These are the basin-mean sand, silt and clay content of the top 30 cm of soil, in percent. Each pixel's three POLARIS layers (0–5, 5–15 and 15–30 cm) are weighted by their thickness.

Texture controls infiltration capacity and how readily a burned soil forms a water-repellent layer or seals, so it shapes how much rain becomes overland flow. The surface 30 cm is used because post-fire runoff is generated at the surface. The GAGES-II columns averaged STATSGO map units, which are about the size of a basin, over the whole profile.

POLARIS (Chaney et al. 2019) is a 30 m probabilistic remapping of SSURGO. Earth Engine serves it as a community dataset (`projects/sat-io/open-datasets/polaris`). On 40 test basins it covered at least 89.5 % of every basin and agreed with STATSGO better than SoilGrids did.

## KSAT_MMH_0_30

`KSAT_MMH_0_30` is the saturated hydraulic conductivity of the top 30 cm, in mm/h. For each pixel, the three POLARIS layers are combined in series as a thickness-weighted harmonic mean, 30 / Σ(dᵢ / Kᵢ): water must pass through every layer, so the slowest one controls. The basin value is the geometric mean of the pixel values, because conductivity is log-normally distributed and spans orders of magnitude.

Comparing Ksat with `StormPeakInt_mmh` is the most direct way to say whether a storm exceeds the soil's capacity to absorb it. It replaced `PERMAVE`, a whole-profile STATSGO permeability. The source is POLARIS `ksat` (stored as log10 cm/h).

## BFI_AVE

`BFI_AVE` is the base-flow index, in %: the share of streamflow that arrives as base flow. It comes from Wolock's (2003) national grid, which interpolates base-flow separations at gaged sites. The grid values are area-weighted over the basin from NHDPlus V2 catchment attributes.

A high base-flow index means a basin that stores water in soils and groundwater and releases it slowly. Such basins usually produce smaller unit-area peaks from a given storm.

No better national source exists, so this is one of two features kept from the Wieczorek et al. NHDPlus V2 catchment-attribute release. The `nhdplus_attrs` input step downloads the release from ScienceBase. It then weights each NHDPlus catchment by its area inside the basin times (1 − its no-data share). `cat_cover` and `n_cat` are the coverage checks.

## TOPWET

`TOPWET` is the basin-mean topographic wetness index, ln(a / tan β): a is the upslope area draining through a point, and β is the local slope. It comes from Wolock's national grid through the same NHDPlus V2 catchment attributes and area weighting as `BFI_AVE`.

It describes how much of the basin's terrain tends to saturate: flat valley bottoms with large contributing areas. It complements `riparian_area_per`. The index depends on the resolution of the DEM it was computed from, but the same grid is used everywhere, so it is consistent across basins.

## BURNED_AREA_PCT

`BURNED_AREA_PCT` is the share of the basin inside the fire perimeter, in %: the area of the basin polygon intersected with the perimeter, divided by the basin's own area. It is 0 for `pre` and `recovered` events.

It is the first measure of how much of the basin the fire affected, and it scales the fire's effect on the flood. It was renamed from `MTBS_burnedarea_per` because perimeters are no longer all MTBS.

Perimeters come from MTBS (1984 to its latest release) and from NIFC for fires since 2024-01-01. NIFC starts on 1 January 2024 because the MTBS 2024 release is incomplete. Where both datasets hold the same fire, the NIFC copy is dropped: a copy is one that shares an IRWIN id, or one where an MTBS perimeter covers more than half of it and the ignitions are within 30 days. Only wildfires are used (MTBS `Wildfire`, NIFC `WF`).

## DaysSinceFire, DaysSinceIgnition

`DaysSinceFire` is the time from the date the basin burned to `burst_start`, in days. The burn date is the ignition date plus the median, over the burned part of the basin, of each pixel's first FIRMS MODIS active-fire detection. Detections count at confidence ≥ 30, from 2 days before ignition to 150 days after. Where FIRMS has no detection, the ignition date is used: before November 2000, or where the burned region is smaller than FIRMS's roughly 1 km pixels. `burn_date_src` records which. `burn_spread_d` is the 10th–90th percentile spread of the detection days, which shows how long the basin took to burn. `DaysSinceIgnition` is the published definition, kept as a variant.

Time since fire is the clock for recovery: ground cover regrows, water repellency breaks down and channels flush. Large fires burn for weeks, so the ignition date can be a month or more from the day a given basin actually burned. In the two test basins, the median burn came 38 and 6 days after ignition. On the reference table, 1,769 of the 2,184 post-fire events have a FIRMS date and 415 fall back to ignition.

Interpret it with care. On the published table, raw days since fire had almost no correlation with peak flow, and most of its apparent pattern was seasonal dryness that `PPET_90` explains.

The data are the NASA FIRMS MODIS active-fire product (Earth Engine `FIRMS`) and the ignition dates from MTBS or NIFC. Both clocks are empty for unburned events.

## dnbr_mean, rdnbr_mean, rbr_mean

These are the mean burn severity over the burned part of the basin, by three Landsat indices:

- dNBR = NBRpre − NBRpost.
- RdNBR = dNBR / √|NBRpre|, with NBRpre floored at 0.001.
- RBR = dNBR / (NBRpre + 1.001).

NBR (normalized burn ratio) is (NIR − SWIR2) / (NIR + SWIR2). The pre-fire image is the median NBR of clear scenes in the two June–September seasons before ignition. The post-fire image is the median of clear scenes from 30 to 121 days after ignition (the initial assessment). Pixels with no clear scene in that period are filled from the first growing season after the fire.

Severity is the intensity of the fire's effect on vegetation and soil, the property that most directly drives post-fire runoff. Three indices are kept because dNBR scales with how much vegetation there was to lose, so equal dNBR in shrubland and forest is not equal severity. RdNBR and RBR are relative forms that correct for that.

They replace the published BAER soil-burn-severity column. That column was missing for 45 % of rows, its gaps tracked fire era, and it held one value per gage across different fires. In the lab, none of the severity variants added measurable skill on the published table, but they carry a physically signed signal in heavily burned basins.

The data are Landsat 5, 7, 8 and 9 Collection 2 Level-2 surface reflectance (30 m), with clouds, shadow, snow and water masked from `QA_PIXEL`. They are computed through Earth Engine by the `burn` input step, per basin and fire. `sev_valid_frac` is the share of the burned region with a clear pre- and post-fire composite.

## dnbr_burned_pct, dnbr_mod_high_pct, dnbr_high_pct (and the rdnbr_ and rbr_ equivalents)

These are the shares of the whole basin, in %, at or above the three severity breakpoints for each index: unchanged/low, low/moderate and moderate/high. The breakpoints are the Parks, Dillon and Miller (2014) corrected thresholds, pooled across their plots and corresponding to CBI values of 0.1, 1.25 and 2.25:

| Index | Unchanged/low | Low/moderate | Moderate/high |
|---|---|---|---|
| dNBR | 0.037 | 0.188 | 0.430 |
| RdNBR | 0.090 | 0.336 | 0.722 |
| RBR | 0.032 | 0.135 | 0.304 |

Shares are measured on the burned region's clear pixels and scaled up to the region's area. They are 0 for unburned events.

A basin-wide share combines extent and severity into one number. The moderate-plus-high share is the standard way post-fire hazard assessments summarise a fire. Using one calibration for all three indices keeps the variants comparable. The data are the same Landsat composites as the severity means.

## MTBS_MOD_HIGH_PCT

`MTBS_MOD_HIGH_PCT` is the share of the basin, in %, mapped as moderate or high severity (thematic classes 3 and 4) in the MTBS annual burn-severity mosaics. It is empty for fires not in those mosaics, which means NIFC-only fires and the most recent years.

It is a variant kept for comparison with the published, MTBS-based practice. MTBS thresholds are set by an analyst fire by fire, so they are less consistent than the fixed breakpoints above. The source is the USFS GTAC MTBS annual mosaics in Earth Engine.

## ratio_LAI_near, n_base_lai

`ratio_LAI_near` is the state of vegetation at the time of the storm, relative to the same season before the fire. It is computed over the burned part of the basin.

- **Numerator:** the median MODIS leaf area index over the 90 days before the burst's day. The window never starts earlier than 15 days after ignition.
- **Denominator:** the mean of the same calendar window in up to five years before the fire. These baselines are season-matched and wholly pre-fire.

A value below 1 means a remaining vegetation deficit. A baseline below 0.1 gives an empty value, because that is bare ground and the ratio is noise. `n_base_lai` counts how many baseline years had data, which makes data availability explicit. Without it, the trees would learn an empty value as a proxy for fire era.

Vegetation intercepts rain, builds soil structure and transpires water. Its recovery is the physical mechanism behind the decline of post-fire flood response.

The published `ratio_LAI` was mistimed: it used the last completed growing season, so 10.5 % of events drew their "post-fire" window from before the fire. Its quality mask also tested the wrong bit and dropped every Aqua retrieval. The corrected timing and mask are used here. In the lab, though, neither version added skill once `PPET_90` was present.

The data are MODIS MCD15A3H collection 6.1 (500 m, 4-day, from July 2002), with retrievals kept only where QC bit 0 = 0, bit 2 = 0 and bits 3–4 = 00. Fires before 2003 have no baseline. The features are computed in 06 through Earth Engine and cached per basin and fire in `cache/veg`. They exist only for post-fire events.

## ratio_NDVI_near, delta_NDVI_near, n_base_ndvi

These are the same vegetation-state measure built from Landsat NDVI (30 m) instead of MODIS LAI: the ratio and the difference of the event-window median against the mean of up to five season-matched pre-fire baselines. A pixel with no clear scene in the 90-day window falls back to a 180-day window, still no earlier than 15 days after ignition. `n_base_ndvi` counts the baselines with data.

Landsat reaches back to 1984 and resolves small burned areas, so this covers the fires that MODIS LAI cannot. The data are Landsat 5, 7, 8 and 9 Collection 2 Level-2 surface reflectance, masked the same way as for severity. They exist for post-fire events only.

## rf_nbr_near, rf_nbr_gs, no_gs

These are the Landsat NBR recovery fraction over the severely burned pixels: those with RBR at or above the low/moderate breakpoint (0.135) and a pre-to-post NBR drop of at least 0.1, so that the ratio is stable. For each pixel, recovery is

`(NBR_event − NBR_post) / (NBR_pre − NBR_post)`

which is 0 for no recovery and 1 for a return to the pre-fire value. The feature is the median over the severe pixels.

- `rf_nbr_near` takes NBR_event from clear scenes in the 90 days before the burst, falling back to 180 days per pixel, and never earlier than 30 days after ignition.
- `rf_nbr_gs` takes it from the last June–September season wholly after ignition and before the event.
- When no growing season has yet passed, `rf_nbr_gs` is 0 and `no_gs` is 1, because nothing has regrown.

It measures recovery where it matters most, on the severely burned ground. It is a fraction of the original loss, so it is comparable across vegetation types. The severity definition is the pipeline's own RBR, so it applies to NIFC fires, which MTBS does not map. The data are Landsat 5, 7, 8 and 9 Collection 2 Level-2, as above. They exist for post-fire events only.
