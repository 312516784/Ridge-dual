# The frozen forecast and comparator checkpoints

The base forecast uses fixed parameters and a rolling observation history. The [feature calculation](../../inputs/features.py), [seasonal reference](../../inputs/seasonal.py) and [frozen predictor](../../inputs/frozen_reference.py) implement the steps below.

## Warm fitting calendar

Use a continuous daily series from 1 January 2020 through 31 December 2022. The issue date is the final date in a 45-day history. Keep it if all 30 subsequent targets exist and belong to **one** calendar year. A history can cross a year boundary. Of 1,022 otherwise complete candidate issues, 29 straddle each of the two target-year boundaries. Counting by target year gives 292, 336 and 336, hence 964. The first retained history ends on 14 February 2020. The next two target years begin with forecasts issued on the preceding 31 December. The [calendar](warm_calendar.csv) lists the retained issues.

|Target year|First issue|Last issue|Count|
|---|---|---|---:|
|2020|14 February 2020|1 December 2020|292|
|2021|31 December 2020|1 December 2021|336|
|2022|31 December 2021|1 December 2022|336|

## Direct features

Use the historical calendar through $o-D$, with issue day $o$ an integer Gregorian ordinal. Work in units standardized by the window and pollutant. Let $p$ be the latest valid value in 45 days, $l$ the valid-only 45-day mean and $s$ the valid-only seven-day mean. Unsupported locations are excluded from the forecast. With $k$ valid short-term observations, set $a=\min(2,7-k)$. Let $m$ be the mean of valid observations over the same seven days in the first available aligned square of side 4 or 16, with $l$ as a fallback. Use $u=(\sum y+a m)/(k+a)$, with the sum over the $k$ observations. If $k=0$, use $s=u$.

The six common columns are an intercept, sine and cosine at $2\pi o/365.2425$, and three location contrasts. Construct row and column coordinates evenly spaced on $[-1,1]$ and their product, then center and orthogonalize the three columns in order on the window domain, normalizing by root mean square. Each of the six pollutants contributes eleven columns.

1. Use $p,s-p,l-s$.
2. Use $u-P_4u$ and $P_4u-P_{16}u$, where $P_j$ replaces each value by its domain mean within the aligned square of side $j$.
3. Subtract the vertical neighbor mean of $u$ from its horizontal neighbor mean at offsets one and two, excluding the center. Use zero when either direction has no valid domain neighbor.
4. Multiply each of the three location contrasts by $p$.
5. For $n$ valid values in three days with mean $r$, use $(r-s)n/3$ and $[r-\max(1,l+0.75)]_+n/3$. Set $r=s$ when $n=0$.

The stored design thus has $6+6\cdot11=72$ entries per cell. The same design feeds every lead. The stored lead vectors are linear interpolants of the fitted knot coefficients.

## Direct warm fit

For each output pollutant, let $B$ be the matrix of five coefficient vectors with 72 elements each. Let $a_h$ be the five linear interpolation weights at lead $h$ on knots $(1,7,14,21,30)$. A valid cell with issue-time design $X$ contributes the squared error of $X^\top B a_h$ against the standardized target minus the seasonal reference archived at issuance. Average over the valid cells and leads verified on each target date, then sum those daily losses with discount $0.98$ per calendar day. The warm ridge term is $0.01\sum_{i,j} p_i B_{ij}^2$. The multipliers are 1 on the first 39 columns (intercept, six channel groups and annual terms), 5 on the three spatial contrasts, 8 on their 18 persistence interactions, 2 on the six trend terms and 6 on the six peak terms. For adjacent knots at distance $g$, add $0.005/g$ times the squared Euclidean difference of their coefficient vectors.

The warm estimator clips the segment toward the regularized solution against up to four historical blocks, with 90-day boundaries measured from the first issue and an absolute squared-loss allowance of 0.01. These settings concern the separate fitting of the base predictor. At replay the base stays frozen and the online residual correction uses the objective and allowance in the paper. See inputs/estimator.py, inputs/stream.py and train() in inputs/fit_backbone.py.

## Seasonal component and mixture

During warm fitting each finite standardized value contributes to the left and right slots with weights $1-f$ and $f$, where $f$ is the fractional part of the slot coordinate. For a fixed slot and pollutant, denote the accumulated weighted sum and mass at a cell by $S_i,m_i$. The regional prior is $\mu_*=\sum_i S_i/\sum_i m_i$ (zero for an empty bin). The local mean is $(S_i+10\mu_*)/(m_i+10)$ and confidence is $\min(1,\max(0,(m_i-6)/12))$. Activation requires a span of at least 365 days from the first observation and at least 219 observed days. At replay these slot estimates stay fixed while the last valid observation date can change.

Linearly interpolate the two adjacent annual slots for the mean $M(v)$ and confidence $c(v)$ at date $v$. The slot coordinate is $12(v-v_0)/365.2425$ modulo 12, anchored at 1 January 2000. Let $v$ denote the date of the latest valid value and $h$ the lead. For the active seasonal reference use

$$
s_h=p+\min(1,(h-1)/6)\min[c(v),c(o+h)]
\{M(o+h)+(p-M(v))e^{-(o-v+h)/9}-p\}.
$$

At lead one, or when the seasonal state is inactive, this returns persistence. The fixed forecast head uses $h$ even at positive reporting lags. The direct prediction $f$ adds the lead-specific 72-column linear correction to $s_h$. For the two differences $A=p-f$ and $B=s_h-f$, form the vector $z=(\bar A,\bar B,A-\bar A,B-\bar B,1)$ with spatial means on common issue support. The frozen output is the nonnegative part of the back-transformed $f+z^\top\theta$.

For each lead and species, the warm fit estimates $\theta$ against the standardized target minus $f$. The calibration step accumulates Gram and cross-products divided by the valid cell count, discounted by $0.98$ per elapsed day. The diagonal ridge penalties in column order are $(0.05,0.05,0.20,0.20,0.10)$. The prior for the first coefficient decreases linearly from 0.80 to 0.15 over leads 1 to 30. The second is 0.10 and the rest are zero. Each of the first two pairs of coefficients is nonnegative with sum at most one. The bias is unconstrained. The fitting code eliminates the bias and solves the slope problem on the product of the two triangles. These parameters are separate from the online residual head. See inputs/fit_backbone.py and inputs/calibration.py.

## Comparator selection

The file training.csv contains window-specific stopping or selection records and checkpoint fingerprints. Match them to epoch_logs.csv by model and window. FieldForecaster validation occurs at epochs 1, 3 and 5, with the lowest 2023 mean physical MSE across pollutants selected separately per window. ADAPT-Z and COSA share these base fits. The adapter and projection learning rates are separate from the base-training rate. The online STBP sensitivity keeps the earlier warm checkpoints fixed. A digest verifies identity given a candidate file and does not substitute for that file.
