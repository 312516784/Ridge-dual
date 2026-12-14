# Pairwise exchange of projected forecasts

These three comparators start from the same signed Ridge-dual forecasts in the 2024 replay with reporting lag $D=0$. Each window first projects its own value to $z=\max(p,0)$. Exchange changes the output only. The residual learner never receives exchanged values.

## Order of operations

Use the eligible sites in each window and match latitude and longitude by rounding both coordinates to nine decimal places. Sort the original window identifiers lexicographically, form all unordered pairs in that order and skip empty intersections. Each pair acts once on the **current** forecasts at all its shared sites. Updates take effect before the next pair. A site with one owner is unchanged.

In the manuscript's window numbering, the sorted identifiers are Coast (6), Alluvial plain (5), Coastal cities (8), Lakes (7), Basin (2), Mountains (1), River valley (4) and Plateau (3). The two eastern intersections are $(6,5)$ and $(8,7)$. The 4,096 four-owner sites in the southwest participate in all six remaining intersections, in order

$$
(2,1),\quad (2,4),\quad (2,3),\quad (1,4),\quad (1,3),\quad (4,3).
$$

Each owner can therefore change three times at such a site. The capacity of a later pair depends on earlier updates.

## Capacity at a shared site

Fix an issue, lead, pollutant, pair $(a,b)$ and shared site. Write $x_a,x_b$ for the current forecasts, initially $z_a,z_b$. For owner $r$, let $\sigma_r$ be the warm-period standard deviation for this pollutant, $w_r=1/\sigma_r$ and $q_r$ the owner's fixed warm-period 90th percentile (P90). Both reference quantities use the 2020–2022 calibration period. A signed transfer $\delta$ gives

$$
x'_a=x_a+\delta/w_a,\qquad x'_b=x_b-\delta/w_b .
$$

In exact arithmetic this preserves $w_ax_a+w_bx_b$. To move toward agreement without crossing, the sign must be $s=\operatorname{sign}(x_b-x_a)$ for a nonzero transfer and the magnitude cannot exceed

$$
C_0=\frac{|x_b-x_a|}{\sigma_a+\sigma_b}.
$$

If the forecasts coincide, set $C=0$. If the cutoffs coincide, use $C=C_0$. Otherwise let $\ell$ denote the owner with the lower cutoff and $u$ the other owner. Let $s_\ell=s$ if $\ell=a$ and $s_\ell=-s$ if $\ell=b$. With $[v]_+=\max(v,0)$, the full capacity is

$$
C=\min\left(C_0,
\begin{cases}
2w_\ell[q_\ell-x_\ell]_+ & s_\ell=+1,\\
2w_\ell[x_\ell-q_u]_+ & s_\ell=-1 .
\end{cases}
\right)
$$

For a common target $q_\ell\le y<q_u$, only owner $\ell$ contributes to the high-concentration error. A positive move for this owner keeps the midpoint of its old and new forecasts at or below $q_\ell$. A negative move keeps the midpoint at or above $q_u$. In either case its absolute error cannot increase for any such $y$. When $y\ge q_u$, both owners contribute and contraction at fixed weighted mean cannot increase their weighted sum of absolute errors by convexity. Below both cutoffs neither contributes. This argument concerns pooled error before rounding. It gives no guarantee for an individual window's overall error or miss rate.

## Balanced exchange

For a fixed issue, lead, pollutant and pair, compute signed half capacities $v_i=s_iC_i/2$ for all sites $i$ in the pair's intersection $I_{ab}$. Define

$$
P=\sum_{i\in I_{ab}}[v_i]_+,\qquad
N=\sum_{i\in I_{ab}}[-v_i]_+,\qquad M=\min(P,N).
$$

Use $\delta_i=(M/P)[v_i]_+-(M/N)[-v_i]_+$, setting a ratio with zero denominator to zero. If either direction is absent, no site moves. Otherwise both directions transfer the same weighted amount $M$. Thus $\sum_i\delta_i=0$ and each window also retains its spatial total for that issue, lead and pollutant in exact arithmetic.

## Signed half-capacity and full-capacity exchange

For each pair and pollutant, estimate the direction separately for lead groups $G$ of 1–7, 8–14 and 15–30 days. On issue date $o$, use the two seven-day target blocks $B_1=[o-14,o-8]$ and $B_2=[o-7,o-1]$ with inclusive endpoints. For each owner $r$ in the pair, the mean forecast error in block $B$ is

$$
e_{r,B,G}=\frac{\displaystyle\sum_{d\in B}\sum_{h\in G}\sum_{i\in I_{ab}}
\left(z_{r,d-h,h,i}-y_{d,i}\right)}
{7\,|G|\,|I_{ab}|}.
$$

Here $z_{r,d-h,h,i}$ is the original projected forecast issued on $d-h$ for lead $h$, before any exchange. A target date enters the calculation only when all 30 leads are available. The first 44 issues retain projection alone. Of 337 issues, 293 are eligible, starting on 13 February 2024.

Set $g=+1$ if $e_{a,B,G}<0<e_{b,B,G}$ in **both** blocks and $g=-1$ if $e_{b,B,G}<0<e_{a,B,G}$ in both. In every other case, including zero error in either owner or either block, set $g=0$. At site $i$ use

$$
\delta_i=
\begin{cases}
\rho s_i C_i & s_i=g\ne0,\\
0 & \text{otherwise},
\end{cases}
\qquad
\rho=\tfrac12\ \text{or}\ 1 .
$$

The two choices give signed half-capacity and signed full-capacity exchange, respectively. These rules allow each window's spatial total to change. The full step doubles the half step on identical input states in exact arithmetic. This ratio need not hold after earlier pairs have changed the state. Even a full step can stop short of agreement because of the P90 limit. Full averaging in the paper instead assigns the unweighted site mean to every owner.

All three algorithms use binary64 arithmetic in the pair loop and cast the output once to binary32. The full rule rounds the gap, capacity and endpoint calculations inward to avoid crossing. The formulas above describe real arithmetic.

## Worked example

Let $(\sigma_a,\sigma_b)=(1,2)$ and $(q_a,q_b)=(9,11)$. Use two sites with $(x_a,x_b)=(8,20)$ and $(14,5)$. The respective full capacities are 2 and 3. For the first site the cutoff bound lowers the no-crossing limit from 4 to 2. The signed half capacities are $+1$ and $-1.5$.

| Rule | Site 1 after exchange | Site 2 after exchange |
|---|---|---|
| Balanced | $(9,18)$ | $(13,7)$ |
| Signed half, $g=+1$ | $(9,18)$ | $(14,5)$ |
| Signed full, $g=+1$ | $(10,16)$ | $(14,5)$ |

Balanced exchange preserves the two spatial totals of 22 and 25. All three preserve the weighted site totals of 18 and 16.5 before rounding.
