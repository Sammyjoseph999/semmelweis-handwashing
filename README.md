# Semmelweis and handwashing: how strong is the evidence?

In mid-May 1847 Ignaz Semmelweis made doctors and students in Clinic 1 of the Vienna General Hospital wash their hands in chlorinated lime. Deaths from childbed fever fell. This project re-examines the hospital's monthly records with an interrupted time-series model, a scan for where the series actually breaks, fake-date (placebo) tests, and the midwives' clinic as a comparison.

![Monthly deaths](images/preview.png)

## Results

| Check | Result |
|---|---|
| Best-fitting month for a single drop (Jan 1845 to Jun 1848, 42 candidates) | **June 1847**, the first full month of handwashing |
| Fake start dates (1842-1846) with a drop as large | 0 of 53 |
| Change in death odds at June 1847 (segmented model) | 0.21 [0.07, 0.65]; [0.02, 2.24] when widened for month-to-month dependence |
| Clinic 1 / Clinic 2 death rate, 1841-1846 | 1.5 to 4.1 times, every year |
| Clinic 1 in 1848 | 1.27%, below Clinic 2's lowest year before (2.04%) |
| Deaths, June 1847 to March 1849 | 142 observed, 663 expected without the change: about 520 fewer [340, 784]; [196, 1181] widened |

![Break scan](images/break_scan.png)

## Findings

- **The drop is real and lands on the right month.** Of every month from 1845 to mid-1848, a single change in level fits best at June 1847; no fake date in the earlier years produces a drop as large; and months after the change are lower than months before (rank test p = 7e-9).
- **Its exact size is uncertain.** Deaths came in runs of bad months (lag-1 autocorrelation 0.63, variance 10 times binomial). Allowing for that makes the monthly model alone inconclusive about the size. The yearly clinic comparison is the clearest summary.
- **A plain before/after average hides the 1846 epidemic and an early-1847 dip.** Deaths had already fallen from December 1846 to March 1847, then spiked in April 1847, before handwashing began.
- **The two data tables disagree.** The monthly table has 6-16% fewer births each year than the yearly table, with nearly identical deaths, and has no row for December 1841.

## Method

- `semmelweis.py`: binomial model of monthly deaths out of births (logit), with calendar-time trend, one seasonal harmonic, a change in level and in trend at June 1847, and quasi-binomial dispersion. Tests in `tests/` check it on simulated series, including that its intervals cover the true effect about 95% of the time.
- Two pitfalls found and avoided along the way: statsmodels' `scale="X2"` with a two-column count response gave standard errors about 18 times too small, and Newey-West robust errors covered the true effect only about 73% of the time in simulation because only 22 months follow the change. Autocorrelation is handled instead by an AR(1) widening of the interval, and by the break scan and placebo dates, which need no variance formula.

## Data

`datasets/monthly_deaths.csv` (Clinic 1, January 1841 to March 1849, 98 months) and `datasets/yearly_deaths_by_clinic.csv` (both clinics, 1841-1846), as distributed with the DataCamp project of the same name. The figures come from Semmelweis's 1861 book on childbed fever.

## Running it

```bash
pip install -r requirements.txt
pytest -q
jupyter nbconvert --to notebook --execute notebook.ipynb --output notebook.ipynb
```

## Limits

- One hospital, observational records, and handwashing was not the only change in 1847. The timing and the clinic comparison make it the most likely cause, as Semmelweis argued, not a proven one.
- Clinic 2 has yearly data only to 1846, so there is no comparison series after the change.
- The AR(1) widening is a rough adjustment; a full time-series model of the epidemic would be the next step.

## License

MIT for the code. The data are historical public records.
