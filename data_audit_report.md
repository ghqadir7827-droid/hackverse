# Data Audit Report

- **Total Candidate Records**: 39
- **Total Job Records**: 78
- **Total Matching Pairs**: 496
- **Train / Val / Test Partition**: 343 / 68 / 85
- **Zero-Leakage Guarantee**: PASSED (Candidate groups strictly isolated)

### Label Provenance Breakdown
```json
{
  "dataset": 5,
  "hard_negative": 18,
  "weak_supervision": 211,
  "synthetic": 119,
  "ontology": 143
}
```

### Fit Class Distribution
```json
{
  "SAFE_FIT": 213,
  "STRETCH_FIT": 144,
  "REACH_FIT": 18,
  "POOR_FIT": 121
}
```
