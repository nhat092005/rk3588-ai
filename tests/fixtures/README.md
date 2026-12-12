# Test fixtures

Frozen expected outputs and real inputs for `test_core`, `test_rknn` and `test_npu_trace`. Written once from the old repo `nhat092005/rk3588-legacy`, tag `legacy-final` (commit `1bc04d3`). The generator scripts (`tests/make_fixtures.py`, `tests/make_trace_fixtures.py`) were removed on 2026-12-12; the last commit that has them is `f8ef63b`.

| File | Content |
|---|---|
| `core_expected.npz` | Expected outputs of `ai.core`: protocol constants, eval sets, dataset fingerprint, prediction matching, RKNN dump backend |
| `rknn_expected.json` | Expected outputs of `ai.core.rknn`: eval_perf parsing (layers, frequencies), hybrid layer selection, h5 export record, calibration sampling and PNG digests |
| `eval_perf_debug_int8_core0.txt` | Real `eval_perf(perf_debug=True)` output of the baseline INT8 model on CORE_0 |
| `step1_silu_dtypes.json` | Tensor dtypes of the step-1 quantization cfg of the SiLU baseline |
| `submit_trace_slice.log` | Slice of a 3-core submit trace log |
| `submit_trace_slice_summary.txt`, `submit_trace_slice_diff.txt` | Expected outputs of `summarize` and `diff_cores` on the slice |

Changing a fixture changes what the tests accept: do it only on purpose, in its own commit.
