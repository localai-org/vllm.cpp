ID: ISSUE-LOCAL-01MA8DXEQN4H2P33MF36459VCP
Title: NemoChonk W1 forward fixture predates the required vision image ids that the Tekken tokenizer change added
Row: NEW-CANDIDATE-PORTS
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-20
Updated: 2026-12-20
Closed: 2026-12-20

## Problem

`TinyConfig()` in `tests/vllm/models/test_nemochonk_forward.cpp:137-144` builds its synthetic `params.json` with a `vision_encoder` object that ends at `spatial_merge_size`. Line numbers are those of `2775e5cc8`. Main made `vision_encoder.image_token_id`, `image_break_token_id` and `image_end_token_id` required in `c68008bfb` (pull request #3636, the Tekken v15 tokenizer binding): `src/vllm/model_executor/models/nemochonk_config.cpp:298-303` reads the three keys with `ReqInt`. W1 was written against the main that preceded that change, so the fixture predates the keys. The gap surfaced when `row/NEW-CANDIDATE-PORTS-nemochonk-w1` was rebased onto `c68008bfb`: `ParseNemoChonkParamsJson` throws `NemoChonk params.json: vision_encoder carries no field 'image_token_id'` from `TinyConfig`, and `test_nemochonk_forward` reports 7 of 17 cases. Ten cases throw, at `tests/vllm/models/test_nemochonk_forward.cpp:457`, `:481`, `:503`, `:987`, `:1002`, `:1065`, `:1159`, `:1213`, `:1243` and `:1263`. Fix: the fixture carries the three keys with the values of the pinned `tests/fixtures/nemochonk/params.json:59-61` (10, 12 and 13). The parser stays as main defines it, because an optional field would change main's behavior. No assertion changes and no product file changes.

## Resolution

2026-12-20: fixed in this branch. `TinyConfig()` (`tests/vllm/models/test_nemochonk_forward.cpp:137-148`) carries `image_token_id` 10, `image_break_token_id` 12 and `image_end_token_id` 13 after `spatial_merge_size`, with a comment that names the pinned values at `tests/fixtures/nemochonk/params.json:59-61`. The parser is unchanged: `src/vllm/model_executor/models/nemochonk_config.cpp:298-303` still reads the three keys with `ReqInt`, and no assertion changed. Evidence on `thalia` (aarch64, GCC 16.2.1, Release, `taskset -c 32-127`, run from the repository root), in `build` and in `build-sanitize` (`VLLM_CPP_SANITIZE=address,undefined`). RED before the fix on `2775e5cc8`, with both directories current with that tree: `test_nemochonk_forward` reported 17 cases with 7 passed and 10 failed, and 58633 of 58633 assertions. Each failed case read `test case THREW exception: NemoChonk params.json: vision_encoder carries no field 'image_token_id'`, at `:457`, `:481`, `:503`, `:987`, `:1002`, `:1065`, `:1159`, `:1213`, `:1243` and `:1263`. GREEN after the fix: `test_nemochonk_forward` 17 of 17 cases and 59094 of 59094 assertions, `test_nemochonk` 16 of 16 and 223 of 223, `test_nemochonk_tokenizer` 6 of 6 and 100 of 100, `test_model_registry` 24 passed with 1 skipped and 1299 of 1299, and `test_model_loader_gguf` 16 of 16 and 71 of 71, in both directories, with no sanitizer output. Only `test_nemochonk_forward` needed a rebuild, because no product file changed.

Mutation in both directories, each restored byte-for-byte: the fixture restored to the `2775e5cc8` blob `78b0aa162` without the three keys turns `test_nemochonk_forward` RED again with 7 of 17 cases and the same ten lines. The fixed file came back as blob `670e69869` (sha256 `bd9e5d81b3939b1d97d31bc0af5cd7ef6e7dd07303172085c53d0e65fda22f59`), the tree was rebuilt in both directories, and the test reported 17 of 17 cases and 59094 of 59094 assertions again.

The same change corrects three records that `c68008bfb` made stale. `.agents/specs/nemochonk-nano-w1-cpu-text-forward.md` discharges the Tekken tokenizer binding under `## Owed` and states that the forward refusal follows a successful tokenizer binding. `.agents/specs/nemochonk-nano-w0-config-and-census.md` re-anchors three line citations that main and this branch moved.
