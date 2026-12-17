# Repair a rejected plan

Only edit `survey/plan.json`. Read the reported violations, current plan and preceding round facts supplied by the caller. Use the supplied field rules or [look up the exact fields](fields.md).
Preserve valid entries, evidence, stable IDs, checkSpec, prior check and change history. For a missing output use only a measurement actually made this round. Never refit or invent results to pass.
Check the entire corrected plan against [round rules](round.md) without redoing the survey. A repair that introduces another violation fails. The worker allows one repair and owns validation and recording. Locally run plan check before record.
