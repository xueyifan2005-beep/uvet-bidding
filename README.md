# Which ad impressions are worth a higher bid?

If I raise a bid by 10%, where can I cut spending to pay for it?

[Criteo randomly varied ad bids](https://huggingface.co/datasets/criteo/uvet-benchmark) between 80% and 120% of the usual amount. I used that experiment to estimate when the extra spend paid off. The key question was how much I could learn from similar impressions.

## What the UVET paper did

[Betlei et al.](https://openreview.net/forum?id=yaAz2Trarn) used a decision tree to group impressions by how value and cost changed with the bid. One group accounted for nearly half the impressions. For that group, the rule kept the usual bid 78% of the time and cut it by 10% the rest of the time.

I reconstructed the paper’s four groups (Tables 2 and 16), kept the tree fixed and used linear programming to allocate the budget. On the paper’s random split, I measured **0.96% more ad value and 0.14% more spend** than leaving bids unchanged. The budget constraint applies during training, so test spend can drift.

## What I changed

I wanted to see if some impressions within that large group deserved higher bids. I used similar past impressions to suggest a bid, giving closer matches more weight (*Gaussian kernel smoothing*). I checked those suggestions on separate training records (*cross-fitting*).

I split each original group by suggested bid. Five possible bids gave me up to 20 groups. I then used linear programming to allocate spending across them. With few nearby examples, the model relied more on the original group’s cost and value curves.

## How much did similar examples matter?

An early version overspent by 21.88%. I added a test to see how the model would behave if I removed close matches from training.

Each impression has five anonymous features. I sorted the training values for each feature and divided them into ranges containing roughly equal numbers of records (*quantile binning*). Two impressions matched if they fell in the same range on **all five features**.

For the first impression in Criteo’s test file, the platform placed its usual bid. Here’s how my recommendation changed.

| Definition of a match | Matching training records | Model’s bid |
| --- | ---: | ---: |
| Narrow ranges, up to eight per feature | 2,033 | 10% higher |
| Wider ranges, up to four per feature | 40,706 | 20% lower |

I kept matches together and randomly divided the groups into four sets, or *folds*. To score an impression, I trained on the other three folds. Both tests used this **grouped four-fold cross-validation** procedure.

## Results on 21.7 million test impressions

After the overspend, I reserved 2% of the training budget. Changes below are relative to keeping every bid unchanged. Each row averages ten ways of grouping the same data.

| Matches excluded from training | Total ad value | Spend |
| --- | ---: | ---: |
| Close matches | +3.27% | −1.25% |
| Wider range of matches | +1.75% | −0.23% |

The gain shrank when fewer close examples were available. Criteo’s value metric is anonymized, so I can’t translate it into profit. I used the test set during development, and all records come from the same two weeks. I’d want to check the result on a later campaign.

<details>
<summary>Comparing both methods at equal spend</summary>

I refit both allocations on the same remaining training records. I then used observed test spend to interpolate between policies computed in advance. This separate calculation estimates value at the original spending level.

| Matches excluded | Reconstructed UVET | My rule | Difference in value uplift |
| --- | ---: | ---: | ---: |
| Close | +0.78% | +3.54% | +2.76 percentage points |
| Wider | +0.79% | +1.77% | +0.98 percentage points |

In [the results file](results/runs.csv), `_100` and `_98` indicate training budgets. The `_val` columns use validation spend to select a mix of policies. The last column gives the equal-spend estimate.

</details>

## Reproduce the results

Use Python 3.13 to view the saved results.

```sh
python -m pip install -r requirements.txt
python evaluate.py --summary
```

To reproduce the first impression (seed 31001) and rerun the experiment, allow 16 GB of disk space. The download uses curl and verifies SHA-256 hashes. [Criteo’s data license](https://creativecommons.org/licenses/by-nc-sa/4.0/) applies to the source files.

```sh
python prepare.py
python evaluate.py --example
python evaluate.py
python -m unittest -v
```
