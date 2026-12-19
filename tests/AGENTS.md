# Shared library tests

- Extend the nearest suite for a specific failure a new study could encounter.
  Use small inline CPU fixtures, explicit seeds and disabled artifact uploads.
  Keep named study smoke runs in the experiment repo. Historical suites live
  on the `legacy-rllib` tag. Keep the default suite free of framework skips.
- For shared validation, exercise each distinct failure through a representative
  public caller. Match the relevant error so a different guard cannot pass the
  test. Add caller-specific cases for shape, alignment or chronology differences.
- Test scientific invariants directly, including gradient routing, reset and
  bootstrap timing, held-out splits and exact state recovery. Use a small
  compiled integration run per distinct state path. Cross options only when
  their interaction can change the result.
- Keep independent cases visible to pytest. When pruning, check which branches
  and assertions remain. Run the touched suites and the root verification gates.
