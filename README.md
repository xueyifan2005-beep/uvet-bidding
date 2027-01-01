# Which ad impressions are worth a higher bid?

For the first impression in [Criteo’s test file](https://huggingface.co/datasets/criteo/uvet-benchmark), the platform placed its usual bid. In one backtest my model suggested bidding 10% more. When I widened the range of similar examples excluded from training, the suggestion flipped to 20% less.

That reversal is what interested me. If a bidding rule relies on seeing very similar ads in the past, how much does it still help when those examples are missing?

## What I found

Criteo randomly assigned one of five bid levels, from 80% to 120% of the usual bid. That gave me a way to estimate how different bidding rules would have performed across 21.7 million test impressions. I compared each rule with keeping every bid unchanged.

| Bidding rule | Change in total ad value | Change in spend |
| --- | ---: | ---: |
| My reconstruction of the published UVET rule | +0.96% | +0.14% |
| My rule, excluding close matches from training | +3.27% | −1.25% |
| Same rule, excluding a wider range of matches | +1.75% | −0.23% |

Criteo reports an anonymized measure of ad value. The data don’t tell us how that translates into sales or profit.

The two estimates for my rule each average ten ways of splitting up the same records. I used the test set during development. The experiment covers two weeks, so I'd want to test on a later campaign before using these numbers to forecast a return.

## How I chose the bids

In the [UVET paper](https://openreview.net/forum?id=yaAz2Trarn), one group alone accounts for roughly half the impressions. The rule leaves the bid unchanged 78% of the time and cuts it by 10% the rest of the time. I wanted to know whether some impressions in that group were worth more of the budget.

I used similar past impressions to suggest a bid, then checked those suggestions on a separate portion of the training data. For each kind of suggestion, I estimated how much extra value a higher bid would buy. A linear program allocates the budget where the estimated gain per additional unit of spend is highest. When there are few nearby examples, the model leans on the broader group’s spending and value curves.

## What counts as a close match?

Each impression has five anonymous numbers. Take the first number and sort the training records from lowest to highest. Divide them into eight roughly equal ranges. Repeat for the other four numbers, merging ties where necessary. Two impressions count as a match if they land in the same range on **all five** numbers.

The first test impression has 2,033 such matches in the training data. Using four wider ranges per number increases that count to 40,706. I assigned these blocks to four sets at random. To score an impression, I used only training records from the other three sets. The counts above describe just the block containing that impression.

<details>
<summary>Budget checks and comparison with the paper</summary>

I reconstructed the four groups in Tables 2 and 16 and solved for their bids on the full training split. I kept the group boundaries fixed throughout.

An early version that could use training records from the same small grid cell overspent by 21.88%. After seeing overspend at the full budget, I used a 2% reserve for both versions of my rule in the table. The paper baseline uses its full training budget.

I also repeated the comparison with both rules trained on the same remaining records. At equal spend, my rule gained 2.76 percentage points over the baseline when I excluded close matches and 0.98 points when I excluded a wider range. This separate calculation uses observed test spend to interpolate between precomputed policies.

[All runs](results/runs.csv) include changes relative to unchanged bids. The suffixes `_100` and `_98` identify training budgets. The `_val` columns use validation spend to select a policy mixture. The example above uses seed 31001.

</details>

## Reproduce the results

With Python 3.13, install the dependencies and read the saved results.

```sh
python -m pip install -r requirements.txt
python evaluate.py --summary
```

To check the first impression and rerun the experiment, allow 16 GB of free disk space. The download uses curl and verifies both files against their SHA-256 hashes. Criteo distributes the [data under CC BY-NC-SA 4.0](https://huggingface.co/datasets/criteo/uvet-benchmark).

```sh
python prepare.py
python evaluate.py --example
python evaluate.py
python -m unittest -v
```
