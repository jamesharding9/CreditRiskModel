# Credit Default Risk Model

A Python model that estimates each borrower's probability of default, then turns it into expected and worst-case portfolio losses.

## What it does
- Uses the UCI German Credit dataset: 1,000 real retail borrowers with a 30% default rate (loan amounts in Deutsche Marks)
- Fits a logistic regression for probability of default (PD) on loan duration, loan amount, age, instalment burden, current account status, credit history and savings
- Trains on 70% of borrowers and tests on the 30% the model has never seen
- Calculates Expected Loss = PD × LGD × EAD on the 300-loan test portfolio
- Estimates a 1-in-1,000-year loss with the Vasicek model, the basis of Basel capital rules, and checks it with a 20,000-scenario Monte Carlo simulation
- Stress tests default rates and recovery assumptions

## Results

**Default model**
- AUC of 0.80 on unseen borrowers, so it ranks defaulters correctly about 80% of the time
- Average predicted PD of 30.7% against an actual default rate of 30.0%, so it is well calibrated
- Strongest drivers of default: an overdrawn current account, longer loan duration and a higher instalment burden

**Portfolio losses** (LGD 45%, asset correlation 0.15)

| Measure | Loss (DM) | % of exposure |
|---|---|---|
| Total exposure | 1,030,647 | 100% |
| Expected loss | 168,288 | 16.3% |
| Vasicek 99.9% loss | 341,687 | 33.2% |
| Monte Carlo 99.9% loss | 346,011 | 33.6% |

The Monte Carlo result is about 1% above Vasicek. That is expected, because Vasicek assumes an infinitely large portfolio and 300 loans still carry some concentration risk.

**Stress tests**

| Scenario | Expected loss (% of exposure) |
|---|---|
| Base case | 16.3% |
| Default rates × 1.5 | 23.6% |
| LGD rises to 60% | 21.8% |
| Both together | 31.5% |

## Key findings
- The 1-in-1,000-year loss is about double the expected loss. Correlation between borrowers, meaning many defaulting together in a bad economy, is what drives the bad year
- Losses are highly sensitive to assumptions: a combined stress nearly doubles expected loss

## Limitations
LGD and correlation are assumed rather than modelled, the data is older retail lending with an unusually high default rate, and the PD is point-in-time rather than through-the-cycle.

## How to run
pip install numpy pandas scipy scikit-learn
python credit_risk_model.py
