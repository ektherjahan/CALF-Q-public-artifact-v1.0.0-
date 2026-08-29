# Unified fresh-audit validation report

## Completed work

A unified runner was built for six methods:

1. entrywise uniform recovery;
2. uniform Nyström;
3. pilot ridge-leverage Nyström;
4. CALF-U;
5. CALF-W;
6. CALF-U-Certified.

The validation grid used:

- `m = 80, 120`;
- `d = 3, 6`;
- `n = 8, 12`;
- `p = 0.03, 0.08`;
- one repetition;
- one common quadratic two-shots-per-pair nominal budget.

This produced 96 method-level rows over 16 base
configurations.

## Integrity results

- Common kernel hashes across methods: PASS
- CALF-U and CALF-W shared allocations: PASS
- CALF-U and CALF-W shared exact observations: PASS
- All methods stayed within their nominal shot budgets: PASS
- All six methods were present in every validation configuration: PASS
- Deterministic rerun excluding runtime fields: PASS

Raw results SHA-256:

`ffab69d9a7c699ce50b341784cc42800ecc2405118bdc69e068a8ffe232b8973`

## Main validation finding

The operational CALF-U-Certified procedure abstained in all 16 validation
runs. The observed landmark-block stability condition was not certified at this
budget because the rescaled entry-certificate bound was larger than the relevant
observed eigenvalue.

This is not a software failure. The runner completed the sampling, rescaling,
entry estimation, landmark-block construction, eigenvalue analysis, and
abstention path. It indicates that the current distribution-free operational
certificate is too conservative at the tested finite budgets.

An oracle-threshold implementation diagnostic was available in
75.0% of certified-method runs. Its
median relative spectral error was
0.8106. These oracle-audit values use the
true `lambda_r(K)/4` threshold and are therefore not deployable or certified
results. They must not be used as headline manuscript evidence.

## Validation medians by size

|   m | method            |   runs |   completion |       spec |        fro |        mae |   shots |   entries |   runtime |       beta |   oracle_spec |   oracle_fro |   oracle_rank |
|----:|:------------------|-------:|-------------:|-----------:|-----------:|-----------:|--------:|----------:|----------:|-----------:|--------------:|-------------:|--------------:|
|  80 | CALF-U            |      8 |            1 |   1.18054  |   1.20269  |   0.310658 |    6653 |    1119.5 |  2.69238  |   0.576676 |    nan        |   nan        |         nan   |
|  80 | CALF-U-Certified  |      8 |            0 | nan        | nan        | nan        |    6653 |     909.5 |  1.08457  |   0.576676 |      0.801309 |     0.833342 |          12.5 |
|  80 | CALF-W            |      8 |            1 |   0.849418 |   0.97888  |   0.274804 |    6653 |    1119.5 |  1.0659   |   0.576676 |    nan        |   nan        |         nan   |
|  80 | entrywise_uniform |      8 |            1 |   0.652675 |   0.692745 |   0.178125 |    6653 |    3160   |  4.53228  | nan        |    nan        |   nan        |         nan   |
|  80 | pilot_rls_nystrom |      8 |            1 |   0.348814 |   0.577756 |   0.143262 |    6653 |    1119.5 |  1.5939   |   0.576676 |    nan        |   nan        |         nan   |
|  80 | uniform_nystrom   |      8 |            1 |   0.353799 |   0.591621 |   0.14047  |    6653 |    1119.5 |  1.97325  | nan        |    nan        |   nan        |         nan   |
| 120 | CALF-U            |      8 |            1 |   1.18461  |   1.24547  |   0.345846 |   15032 |    1957   |  1.42651  |   0.584795 |    nan        |   nan        |         nan   |
| 120 | CALF-U-Certified  |      8 |            0 | nan        | nan        | nan        |   15032 |    1766   |  0.424051 |   0.584795 |      0.818229 |     0.851151 |          15.5 |
| 120 | CALF-W            |      8 |            1 |   1.00445  |   1.18371  |   0.295771 |   15032 |    1957   |  0.528009 |   0.584795 |    nan        |   nan        |         nan   |
| 120 | entrywise_uniform |      8 |            1 |   0.676077 |   0.712516 |   0.181187 |   15032 |    7140   |  4.78206  | nan        |    nan        |   nan        |         nan   |
| 120 | pilot_rls_nystrom |      8 |            1 |   0.437696 |   0.605861 |   0.148379 |   15032 |    1957   |  1.36594  |   0.584795 |    nan        |   nan        |         nan   |
| 120 | uniform_nystrom   |      8 |            1 |   0.418975 |   0.572676 |   0.134925 |   15032 |    1957   |  1.37941  | nan        |    nan        |   nan        |         nan   |

## Interpretation

The unified experimental infrastructure now works and passes its fairness and
accounting checks. The validation does not support inserting a successful
CALF-U-Certified performance claim into the manuscript. Before launching the
entire five-size grid, the certification rule or the budget regime should be
reviewed because the present operational certificate is vacuous at the tested
budgets.

The existing distinction must be retained:

- CALF-U-Certified is the theorem-friendly object;
- CALF-U and CALF-W are empirical factorized implementations;
- the oracle-audit reconstruction is only a code diagnostic;
- no hardware-advantage claim is involved in this audit.
