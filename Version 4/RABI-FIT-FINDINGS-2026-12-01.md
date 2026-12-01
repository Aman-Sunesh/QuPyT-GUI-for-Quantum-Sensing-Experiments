# Rabi fit findings for the Antenna response tab (Dec 1, 2026)

What we learned on Dec 1 from re-checking the EduKit Rabi runs of Nov 20, and what it means for `antenna_response_tab.py`.
No code was changed. Labels: **[meas]** measured, **[fit]** fit result, **[calc]** computed, **[est]** estimate.

## Sources

- Lab book: `QZabre-data/2026-11-20_analysis/LABBOOK.md` (Drive folder "QZabre"), with `run_table.md`, `HOWTO.md` and per-run plots in `fits/`.
- Plots from the Dec 1 check: `debug/rabi_two_runs_fits.png` and `debug/rabi_three_more_runs.png` (repo root, untracked).
- Code: `Version 4/antenna_response_tab.py` (line numbers as of commit `2f5be01`).

## 1. Every large mismatch between the tab and EduControl is now explained

On Nov 20, nine runs had a large difference between the qzabre fit and EduControl's `freq0`. All nine are accounted for:

| Run | Driven freq (MHz) | Amp | EduControl | qzabre fit | Cause | Use the number? |
|---|---|---|---|---|---|---|
| 15:53:21, 16:51:55 | 2862.7 | | 10.02 MHz | 8.90 ± 0.02 MHz [fit] | EduControl fit locked onto the wrong frequency | Yes, qzabre |
| 17:04:12 | 2981.9 | 0.15 | 17.45 MHz | 3.19 ± 0.03 MHz [fit] | Same | Yes, qzabre |
| 13:52:08 | 2853.96 | 0.3 | 15.39 MHz | 13.80 ± 0.05 MHz [fit] | Heavy damping, but ~5 clear periods and a sharp χ² minimum | Yes, qzabre |
| 17:52:18 | 2866.80 | 0.3 | 11.93 MHz | 13.60 ± 0.49 MHz [fit] | One dip, then flat. χ² minimum is broad (~10-18 MHz) | **No.** Neither value is reliable |
| 14:38:48, 14:39:27, 14:41:49 | (none) | | | | `$freq` typed in GHz (2.86966) into a Hz field, so the MW ran at ~3 Hz: **no drive** | **No.** Noise |
| 13:43:01 | | | 9.14 MHz | 0.14 MHz ± inf [fit] | 50 ns step, 30 points: Nyquist limit 10 MHz [calc], aliased | **No** |

Run 17:52:18 was driven almost exactly at the 2.87 GHz zero-field center, where dips from different NV orientations overlap. [est] Several Rabi frequencies then mix and cancel within one period.

## 2. Gaps in the tab's checks

### 2a. GHz runs are converted and only warned, but they were never driven

`read_microwave_settings` (lines 151-157) sees a saved `$freq` between 1 and 10, multiplies by 1e9, and adds a conversion *warning* (line 259-260). The run stays in the plots at ~2.87 GHz.

On the hardware, EduControl used the value as Hz, so the MW sat at ~3 Hz. Those runs contain no Rabi signal at all. Converting the number makes a failed run look like a valid one at 2.87 GHz.

**Suggested change:** treat a GHz-scale `$freq` as a **setup failure** (exclude, gray it out), not as a conversion plus warning. Keep the message so the user sees why.

### 2b. "Periods in window" counts the window, not the visible oscillation

Line 244: `periods_in_window = ptp(t) × f_Rabi`. For 17:52:18 this gives 400 ns × 13.6 MHz ≈ 5.4 periods [calc], so no period warning. Relative uncertainty 0.49/13.6 ≈ 3.6 % [calc], also below the 5 % warning. The only flag it gets is the >10 % EduControl difference.

But the data shows **one dip, then flat**: the oscillation decays in about 0.4 periods (lab book `run_table.md`, row 78). The fit frequency is not determined.

**Suggested change:** count periods up to the decay time (`f_Rabi × T_decay`), not over the whole window. The lab book flags "heavy damping" when this is below ~1.5. Below 1, exclude.

### 2c. The fit error bar can be far too small

For 17:52:18 the fit reports ± 0.49 MHz, but the χ² scan is flat from ~10 to ~18 MHz. For fits to pure noise (14:38:48, 14:41:49), `rabi.py` sometimes also reports small uncertainties.

**Suggested change:** add the two checks the lab book already uses:
1. **SNR:** fitted oscillation amplitude ÷ residual noise. Exclude below ~1 (14:41:49 had SNR 0.2 [fit]).
2. **χ² frequency scan:** scan trial Rabi frequencies (e.g. 1-40 MHz) and measure the width of the minimum. A broad minimum means the frequency is not pinned, whatever the formal error says.

### 2d. Sampling check

13:43:01 used a 50 ns step. No check compares the step to the fitted frequency. **Suggested change:** exclude when `f_Rabi > 0.5 / step` (Nyquist), and warn when there are fewer than ~4 points per period.

## 3. Things that already work

- The EduControl >10 % difference warning (line 38, 220-226) caught all the wrong EduControl fits.
- The 5 %/10 % uncertainty rule and the 1/2 period rule are fine as a first filter. They miss heavily damped and noise-only runs (2b, 2c).

## 4. Also noted

- In the lab book's own plots (`fits/*.png`), the χ² panel title "one clear dip = trustworthy" is fixed text on every plot, including 17:52:18 where the minimum is broad. If the tab ever shows a χ² scan, make the label depend on the scan.
- The lab book entry for 13:52:08 and 17:52:18 was added on Dec 1 (`LABBOOK.md`, after "Earlier runs").
