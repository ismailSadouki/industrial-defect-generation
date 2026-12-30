# Data Verification Report

Date: 2026-12-30

## Prepared datasets

| Split | Images | Classes |
|---|---:|---:|
| train20 | 120 | 6 |
| train100 | 600 | 6 |
| Validation | 2,109 | 6 |
| Test | 2,152 | 6 |

Prepared CSV files were used unchanged:
- data_prep/train20.csv
- data_prep/train100.csv
- data_prep/val.csv
- data_prep/test.csv

## Class mapping

| Class | Index |
|---|---:|
| No Defect | 0 |
| Spaghetti | 1 |
| Stringing | 2 |
| Warping | 3 |
| Layer Shifting | 4 |
| Under Extrusion | 5 |

## Visual inspection

The six class contact sheets in data_prep/contact_sheets/ were inspected.

Inspection status: Completed.

Suspected mixed or incorrect labels: Not reported during inspection.

No labels were changed.

## Limitations

The original duplicate-removal procedure used filenames before `.rf.` and 64-bit visual hashes. It may miss rotated, flipped, or otherwise transformed copies. Therefore, the leakage checks do not prove the absence of all semantic or transformed duplicates.
