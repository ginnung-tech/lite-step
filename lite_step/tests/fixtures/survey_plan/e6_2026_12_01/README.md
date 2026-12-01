# E6 staging runs 5 and 6, 2026-12-01 (groa-worker#983)

Heimdal's survey as rounds 2 and 3 of two carport requests left it. The projects were deleted at the runs'
cleanup, so the files are rebuilt from what the runs kept: the comments on the request, the round-2
instructions (verbatim), the measure verdicts (rmsPx 6.7-11.3; 7.69 and 14.4), `cameras.json` as the run
evidence extracted it (three entries, version 1, `gate: failed`, residualMm 38.7-44.5 in run 5 and 59.3 and
40.6 in run 6; carport-c-corner with no entry in run 6) and the sizes the instructions carried. The camera
reasons are in the format the fit wrote before this fix; their px values are not in the evidence and are
illustrative. The item list of run 5 round 3 is 15 parts, all `met`, as the round reported.

- `run5-round3/`: every photo's fit failed this round, and the plan says 15 of 15 met.
- `run6-round2/`: no photo has a camera, and the instruction calls the sizes measured.
- `run6-round3/`: two fits failed, carport-c-corner was never tried.
