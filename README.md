# Optimizing ad bids on a fixed budget

Where should an advertiser raise bids, and where could they spend less to pay for those increases?

I tested a bidding rule on [Criteo’s UVET benchmark](https://huggingface.co/datasets/criteo/uvet-benchmark), a randomized experiment covering 86.7 million ad impressions. Across ten offline backtests, the rule produced an estimated **3.27% more ad value at 1.25% lower spend** than keeping every bid unchanged.

## Why look within a group?

Criteo randomly assigned one of five bid multipliers, from 0.8× to 1.2×. That makes it possible to estimate how much extra value a higher bid buys for different kinds of traffic.

In the [UVET paper](https://openreview.net/forum?id=yaAz2Trarn), Betlei and colleagues used a decision tree to group impressions by how their cost and value responded to a change in bid. In the four-group model I studied, one group accounted for nearly half the training impressions. The policy kept the usual bid 78% of the time for that group and cut it by 10% the rest of the time.

Could the advertiser do better by choosing *which* impressions to bid less on?

## How the bidding rule works

I kept the four groups and changed how the budget was allocated within them. For each impression, I estimated the cost and value of each bid using similar past impressions. Closer matches carried more weight through Gaussian kernel smoothing.

I used cross-fitting to check those recommendations. One part of the training data suggested bids, and a separate part showed how the five bid levels performed for impressions with each recommendation. Rotating those roles gave me estimates for up to 20 subgroups.

A linear program then allocated the budget across subgroups, giving priority to the largest expected gain per additional unit of spend. Where similar examples were scarce, the rule relied more on the broader group’s cost and value curves.

## Results

All changes are relative to the usual bid. The test set contains 21.7 million impressions. Criteo’s anonymized value metric has no direct conversion to sales or profit.

| Bidding policy | Change in total ad value | Change in spend |
| --- | ---: | ---: |
| UVET, as reported in Table 2 | +0.95% | +0.13% |
| My reconstruction of the UVET baseline | +0.96% | +0.14% |
| Within-group allocation, excluding close matches | +3.27% | −1.25% |

I reconstructed the four groups for the paper’s UVETuncl model and refit the allocation on the full training split, keeping the tree fixed. The last row averages ten grouped splits of the same records. I reserved 2% of the training budget after observing overspend in development. The baseline used the full budget.

## How much did the result depend on similar traffic?

The paper split records at random. I added a separate robustness check because a model that relies on similar impressions may look better when near matches appear in both training and test data.

I divided each of the five features into ranges using training quantiles and kept records that matched on all five ranges together. In four-fold grouped cross-validation, each test impression was scored by a model trained on the other three folds.

For a like-for-like comparison, I refit both allocations on the same training folds and used observed test spend to interpolate between precomputed policies. At equal spend, the estimated gain in value was 3.54% for my rule and 0.78% for the baseline, a difference of **2.76 percentage points**. When I widened the ranges to exclude more near matches, the difference fell to **0.98 percentage points**.

The result is sensitive to how closely new traffic resembles past traffic. I used the test set during development, and all records cover the same two weeks. Performance on a later campaign remains an open question.

<details>
<summary>Find these comparisons in the results file</summary>

The main result uses `grid8` with up to eight ranges per feature. The wider ranges use `grid4`. For each setting, compare `local` and `four_leaf` in the `value_at_equal_spend` column. The results table above uses `value_98` and `spend_98` for the new rule and `value_100` and `spend_100` for the full-budget baseline.

</details>

## Reproduce the analysis

[View the individual runs](results/runs.csv) or print a summary with Python 3.13.

```sh
python -m pip install -r requirements.txt
python evaluate.py --summary
```

To rerun the analysis, allow 16 GB of free disk space. The download uses curl and verifies SHA-256 hashes. The [dataset license](https://creativecommons.org/licenses/by-nc-sa/4.0/) applies to the source files.

```sh
python prepare.py
python evaluate.py
python -m unittest -v
```
