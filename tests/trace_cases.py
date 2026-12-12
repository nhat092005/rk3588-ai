"""Paths of the submit-trace fixtures (also used by the generator)."""

from pathlib import Path

FIXTURES = Path(__file__).resolve().parent / "fixtures"
# A slice of a 3-core trace log and the expected outputs of
# summarize and diff_cores on it (fixtures/README.md).
TRACE_LOG = FIXTURES / "submit_trace_slice.log"
TRACE_SUMMARY = FIXTURES / "submit_trace_slice_summary.txt"
TRACE_DIFF = FIXTURES / "submit_trace_slice_diff.txt"
