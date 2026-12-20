# Test Cases (validation)

| File | Expected | Actual | Result |
|---|---|---|---|
| `valid.csv` | No errors, no warnings | ACCEPTED: 0 error(s), 0 warning(s) / e.g. - | ✅ PASS |
| `missing.csv` | No errors; warning 'N missing values will be imputed' | ACCEPTED: 0 error(s), 2 warning(s) / e.g. 8 missing values will be imputed by the pipeline. Most affected: dep_delay (1), temp (1), humid (1), visib (1) | ✅ PASS |
| `missing_columns.csv` | No errors; warning that missing columns were added | ACCEPTED: 0 error(s), 2 warning(s) / e.g. Missing columns ['wind_gust', 'pressure', 'seats'] were added as empty and will be imputed by the model pipeli | ✅ PASS |
| `unknown_category.csv` | No errors; warnings for new carrier ZZ / dest XXX / origin SFO | ACCEPTED: 0 error(s), 3 warning(s) / e.g. Column 'carrier': unseen category 'ZZ' in 2 row(s) (3, 10). The encoder will ignore it; the prediction is stil | ✅ PASS |
| `invalid.csv` | Errors naming distance, hour, month, sched_dep_time, humid with row numbers | REJECTED: 5 error(s), 1 warning(s) / e.g. Column 'sched_dep_time': non-numeric value 'abc' at row(s) 10. It must be a number. | ✅ PASS |
| `shuffled_columns.csv` | No errors; columns re-ordered to FEATURES order | ACCEPTED: 0 error(s), 1 warning(s) / e.g. Columns were in a different order and have been re-ordered. | ✅ PASS |
| `extreme.csv` | No errors; extreme-value warnings (dep_delay, distance, wind_speed, temp) | ACCEPTED: 0 error(s), 4 warning(s) / e.g. Column 'dep_delay': 2 extreme value(s) (e.g. 1301, 2500) at row(s) 3, 5. Predictions may be unreliable. | ✅ PASS |
| `empty.csv` | Error: file is empty | REJECTED: 1 error(s), 0 warning(s) / e.g. The file is empty. Upload a CSV with a header row and at least one flight. | ✅ PASS |
| `bad_encoding.csv` | Error: encoding is not UTF-8 | REJECTED: 1 error(s), 0 warning(s) / e.g. The file encoding is not UTF-8, so it cannot be read safely. Re-save it as 'CSV UTF-8' and upload again. | ✅ PASS |
| `not_a_csv.csv` | Error: not a CSV text file | REJECTED: 1 error(s), 0 warning(s) / e.g. This does not look like a CSV text file (it looks like Excel/PDF/image/binary). Export it as CSV (UTF-8) and u | ✅ PASS |
