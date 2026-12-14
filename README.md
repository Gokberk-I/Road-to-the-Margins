# Roads to the Margins: Alevi Villages and Rural Road Quality in Turkey

Code for **"Roads to the Margins: Alevi Villages and Rural Road Quality in Turkey"** (Gökberk İba, Boğaziçi University, 2026). The paper is in [`paper/`](paper/roads_to_the_margins.pdf) and on SSRN.

The paper tests a common saying in Turkey, that the asphalt ends where the Alevi villages begin. Using the village-road inventories of four provincial administrations, it shows that the route from an Alevi village to its district centre crosses 2.1 km of unpaved village road, against 0.9 km for other villages, and that within districts the paved share over the five kilometres nearest the village is 12 percentage points lower. Google free-flow driving times for 7,479 villages in 34 provinces show that, at the same route length, geometry and terrain, trips from Alevi villages take 2 percent longer.

## What is (and is not) in this repository

This repository contains the **code** that builds the data and produces every estimate in the paper, the paper's LaTeX source and its figures. It does **not** contain data:

- **Village-level Alevi classification.** Classifying villages by sect is sensitive in Turkey. The link between villages, their coordinates and Alevi status is not published; it is available to researchers on request under restricted access (see the Ethics section of the paper).
- **Google Routes API output.** Google's terms do not allow redistributing it. `access_time.py` re-fetches routes and travel times with your own API key (`GOOGLE_MAPS_API_KEY`).
- **Third-party data** (provincial road inventories, TurkStat population registers, Supreme Election Council results, SRTM elevation, OpenStreetMap) are available from their sources. Scripts that download the road inventories and the SRTM tiles are included; the population and election files are public downloads.

Without the restricted village classification the analysis scripts will not run end to end. They are published so that every step, sample rule and specification can be read and checked.

## Layout

```
paper/                       LaTeX source, PDF and figures of the paper
scripts/
  parse/ normalize/ scrape/ merge/   treatment lists: Kenanoğlu list, Nişanyan's Index Anatolicus, NVI matching
  geocode/                   Nominatim geocoding of villages
  outcome/access_time/       Google Routes travel times, route geometry, terrain, metropolitan sample, Figure 1
  outcome/access_time/osrm/  OSRM routes (road-class speeds)
  scope/                     SRTM site terrain; road inventories from provincial ArcGIS services (cbs_surface/);
                             arterial network and connecting-road shares (anayol_mesafe/)
analysis/                    estimation (main specification and every table, figure and robustness check)
```

Comments and console output are in Turkish.

## Pipeline

1. **Treatment lists** — `scripts/parse/parse_kenanoglu.py` → `scripts/normalize/normalize_isim.py` → `scripts/scrape/nisanyan_alevi.py` → `scripts/merge/nisanyan_kenanoglu_match.py`, `kenanoglu_nvi_eslestir.py`, `nvi_konsolide.py`, `kontrol_havuzu_uret.py`
2. **Geocoding** — `scripts/geocode/*.py`, `scripts/outcome/access_time/geocode_*.py`, `make_control_koyler.py`, `build_allvillage_control.py`, `seed_reuse_stratumA.py`
3. **Routes and travel times** — `scripts/outcome/access_time/access_time.py` (Google Routes, free-flow `staticDuration`), `slope_v2.py`, `turn_metrics.py`, `build_step_fetch_input.py` (route steps); OSRM in `osrm/`
4. **Site terrain** — `scripts/scope/dem_terrain_srtm_tiles.py` (and `_metro`)
5. **Road inventories** — `scripts/scope/cbs_surface/fetch.py` with `provinces.yaml` (Tokat, Sivas, Erzincan), `analysis/20_amasya_cbs.py` (Amasya) (download); `analysis/ll21_envanter_esleme.py`, `ll22_rota_envanter.py` (route overlay); `ll26_yol_talebi.py` (road users); `ll43a/b` (segment geometry and terrain)
6. **Votes** — `analysis/16a_koy_oy_esle.py`
7. **Arterial network** — `scripts/scope/anayol_mesafe/build_arterial_gdf.py`, `mech_split_full.py`
8. **Metropolitan provinces** — `scripts/outcome/access_time/build_stratumB.py`, `assemble_stratumB_fetch.py`, `stratumB_classify.py`

## Paper → code

All estimation scripts load the analysis panel through `analysis/ll_ortak.py`, which defines the sample and the main specification (log travel time on log route length and route and site controls, district fixed effects, district-clustered standard errors). Run them from `analysis/` with the repository root as the argument:

```
cd analysis
LL_ORNEKLEM=A python3 <script>.py ..
```

| Paper | Scripts |
|---|---|
| Table 1 (road surface) | `ll23_asfalt_tablolari`, `ll27_talep_analiz`, `ll43c_hakem_ek`, `ll33_yuzey_sinif` + `ll33b`, `ll37_yuzey_wild`, `ll44_tutarlilik` |
| Figure 1 (map) | `paper/fig1_make.py` (district counts only; no village locations) |
| Figure 2 (paved share by distance) | `ll28_asfalt_profil` (estimates), `paper/figs_make.py` (drawing) |
| Google speeds vs recorded surface | `ll29_google_yuzey_adim` |
| Table 2 (travel-time gap) | `ll1a_ana`, `ll43e_tablo2`, `ll17`/`ll18` (OSRM), `ll15_hakem_yanitlari` |
| Table 3 (metropolitan provinces) | `ll31_buyuksehir` |
| §4.3 size and demand | `ll26`, `ll27`, `ll1d_nufus`, `ll42_nufus_esigi`, `ll10_dagiliklik_nvi`, `ll35_eski_belde` |
| §4.3 votes, Figure 3 | `ll51_chp_iki_seri` (also draws Figure 3), `ll48`, `ll49`, `ll50`, `ll40_kilicdaroglu`; footnotes: `ll46_akp_alevi`, `ll39_hdp_testi`, `ll47_ohal` |
| Appendix A (form, inference, sensitivity) | `ll4a_form_secimi`, `ll3_cikarim`, `ll1b_oster_rv`, `ll41` |
| Appendix B, Table B1, Figure B1 | `ll4b_karsi_olgu`, `ll4c_eslestirme`, `ll24`, `ll25`, `ll34`, `ll38`, `ll43c`, `ll47_ohal`, `ll1c_spur`; `paper/fig3_make.py` |
| Appendix C, Tables C1–C2 | `ll19`, `ll19b`, `ll21`, `ll22`, `ll32`, `ll43d`, `ll45a`, `ll14`, `ll36_betimsel` |

## Requirements

Python 3.10, pandas, numpy, pyarrow, scipy, statsmodels, matplotlib, shapely/geopandas, pyyaml, requests. Fetch steps need a Google Maps API key and network access to the provincial ArcGIS services, Nominatim and OSRM.

## Licence

Code: MIT (see `LICENSE`). The paper text and figures in `paper/` are © the author, all rights reserved.

## Citation

İba, Gökberk (2026). *Roads to the Margins: Alevi Villages and Rural Road Quality in Turkey*. Working paper, SSRN.
