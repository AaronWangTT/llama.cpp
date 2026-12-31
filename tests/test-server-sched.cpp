// The decode calls of the server and the ubatches of the prompt of a request next to other requests, on a generated recurrent model with
// an MTP head in a server context of this process (CPU).
//
//   test-server-sched -m MODEL      MODEL: qwen4exp or qwen35moe with an MTP head (test-llama-archs --mtp)
//   LLAMA_TEST_SCHED_CASES=<case>[,<case>...] runs only these cases (an unknown name is refused)
//
// The server runs with --sched-invariant when the environment sets LLAMA_ARG_SCHED_INVARIANT=1; without it the chunks, kvfull and
// verify-full cases fail (the rules of the server before --sched-invariant). The ubatches of the target and of the MTP draft come from
// LLAMA_BATCH_DEBUG=1 (a draft ubatch carries the h rows of the target as host states on the CPU; where the abort callbacks of the test
// are set they bind each call to its context, see bind_call(): on a device the MTP mirror gets the h rows as device rows, which
// LLAMA_BATCH_DEBUG does not print as states). n_batch 32, n_ubatch 16, MTP n-max 3, checkpoints at
// 4 + n_ubatch and 4 tokens before the end of a prompt. A draft decode call that finds no memory slot (rc 1) clears an idle slot (one KV
// cache for all slots) and decodes the same rows again; a draft decode call that fails (rc != 0, also 1 with no idle slot to clear) fails
// every request with a row in it with "failed to draft" (they are not verified, not drafted again); the other requests go on. The common
// log (the server and the drafter, debug level) of a case that reads it (kvfull, verify-full, draft-full, draft-decline, capacity) goes to
// a file of that case while it runs (LLAMA_TEST_SCHED_LOG.<case>, .verify-full-kept for the kept state of verify-full, else in the temp
// directory, removed when all is OK);
// each read of it ends at a marker line logged through the same logger and starts after the marker of the read before (no marker after
// 1000 waits of 10 ms, not a wall-clock bound: the claims of that read are not judged, the run ends INVALID (rc 2) unless a check failed).
//   chunks: the prompt of B (slot 1) alone, next to a generating slot 0 and next to a prompt of slot 0: the ubatches of its rows have the
//           boundaries of B alone in the target and in the draft and hold no other rows, and no ubatch holds prompt and generated rows;
//           next to the generating slot the first two pieces of B (n_batch) are decoded in one step: the generated tokens do not take
//           the prompt budget
//   verify: two slots generate with drafts of unequal length in the same steps (n_predict 9 and 40): both requests end without an error
//   kvfull: A (100 tokens) generates 150 tokens; the abort callback of the target context holds the server (it never aborts) in the
//           call that decodes A's row at a hold position (100 to 248 in steps of 4, in order; LLAMA_TEST_SCHED_KVFULL_HOLD=<pos>: that
//           one only), B (130 tokens) is posted while A
//           is held and starts in the next step: they do not fit together in the KV cache (256 cells, --ctx-exceed-fail-one). The only
//           call that finds no room is the draft call of A (B is in its prompt and does not draft); both slots run requests, so no idle
//           slot can be cleared: A, its only owner, ends with "failed to draft", B completes. In every attempt: no error other than
//           "failed to draft" or "Context size has been exceeded.", and the prompt ubatches of B are whole pieces of B alone. An attempt
//           (one per hold position, the hold makes it deterministic) whose first call without room is not a draft call is INELIGIBLE
//           (its schedule printed), one whose hold was not reached or did not end with its release after the post of B (expired
//           after 60 s, or released before) INVALID; the first eligible attempt is judged; none in the range = INVALID. It is the first
//           draft-first position of the range only when every attempt before it was INELIGIBLE with a valid hold (a line says so); after
//           an INVALID attempt its checks still run, but the run is INVALID (the first position is not established)
//   verify-full: two slots generate until the KV cache is full in a step with drafts (--cache-ram, --slot-select-reuse): the first call
//           that finds no room is a target call, A (its first slot) fails alone with "Context size has been exceeded." and keeps its
//           state; then a draft call of B alone finds no room (the kept state of A fills the cache): the idle slot of A is saved to the
//           prompt cache and cleared, the same rows of B are decoded again, B completes its 100 tokens; the next request of A loads its
//           state from the prompt cache, the next request of B reuses its state
//   verify-full (second function, the kept state): two slots generate until the KV cache is full in a step with drafts: exactly one request fails with "Context size has
//           been exceeded.", the other one completes; the state that the failed slot keeps goes to the prompt cache when the other slot
//           needs its room, and the next request of the failed slot loads it from there. That state, as the slot holds it when the prompt
//           of that request starts (its slot file: tokens, target, checkpoints, draft, speculative state), is that of the same request
//           stopped at a stop string after the same tokens
//   abort:  the abort callback of the target context stops one decode call while A generates and B processes its prompt: the request
//           of that call fails with "Decode aborted.", the other one completes, and the server answers the next request
//   fail-tail: the first of two decode calls of one prompt run of B (16 + 2 tokens) fails in the target or in its MTP mirror, with the
//           prompt of C2 after B in the same batch and C1 generating: B fails alone, no later row of B is decoded, its empty state stays
//           empty, and C1 and C2 send the tokens of the run without B
//   fail-done: a failed call of the child of an n_cmpl group whose parent has finished, with another request in the slot of the
//           parent: the parent keeps its result and gets no error, the child gets one error, the other request completes
//   fork:   a request with n_cmpl 2 whose last prompt run is decoded after the generated tokens of another slot: the child gets the
//           whole prompt state (no refused call; greedy, the parent and the child send the same tokens and probabilities); under the switch
//           the parent and the child sample with their own seeds (seed, seed + 1), and a backend sampler (--backend-sampling) is refused at
//           the start (without --sched-invariant the child gets the token of the backend sampler of the parent)
//   o5:     the breaks of a prompt are its own: from the same start, no break near the end of a prefix shared with another idle slot,
//           and an extra break with its checkpoint does not move the user message breaks
//   fail-group: fail-tail with B a request of n_cmpl 2 (its child waits in slot 1, C2 in slot 2, C1 in slot 3): the parent and the
//           child fail, the other requests go on as without B. Both cases also abort the MTP mirror of the call with the last prompt row
//           of B (its target call is done), and read the result of each task of B as the server sent it (one error each, no token), the
//           failure lines and the copies to the children in the server trace, and the slots (SLOT_GET)
//   fail-gen: the generated call of B is aborted after B sampled its drafts, the prompt of C2 follows in the same batch: B fails with
//           no token sent twice, no later row of B, an empty state, and C2 sends the tokens of the run without B
//   reuse:  a request starts from the longest valid prefix that the server holds, also one of another conversation (in an idle slot
//           or in the prompt cache), and from 0 without a usable state; the same tokens and probabilities as in a process of its own
//           that computed only that prefix before it
//   restore: a state restored from the prompt cache or from a slot file of another process goes on as the state it was saved from (a
//           process of its own that never restored it); a slot file whose draft section is missing, does not parse or does not fit the
//           server is refused
//   units:  the rules of the scheduler as functions (user message breaks with a large min step)
//   gen:    four slots generate with drafts of unequal length in the same steps: a decode call of the target and of the draft holds
//           the rows of several slots, every ubatch of both contexts holds the rows of one sequence, in the order of the call, and B
//           (slot 1) generates the tokens of B alone
//   fail-ub: the target call of the generated rows of A (slot 0) and B (slot 1) is aborted in the ubatch of B, after the ubatch of A was
//           decoded (the callback fires when the memory holds B's rows of the call; the graph of A's ubatch was polled in the call
//           before; a call that began before the callback was armed is INVALID); C (slot 2) prompts in calls of its own meanwhile (its
//           prompt rows before and after the failed call are printed). Both owners of the call end with one error and got the first
//           tokens of their requests alone (none twice), the next request of A reuses no row of the call, C completes with the tokens
//           of C alone, and the server answers the next request
//   fail-draft: one KV cache for all slots (kv_unified); C (slot 0, n_predict 6, sent first), A (slot 1) and B (slot 2) draft in the
//           same calls until C's last token, which C generates without a draft (or the step before it, where C drafts step 0 only, its
//           limit): there the draft decode call at draft step 1 of A and B alone returns -1 (the test hook of common: LLAMA_TEST_DRAFT_FAIL=1:1,2 with LLAMA_TEST_FLAG=1, read when the server starts)
//           and C keeps the batch's slot. A and B each end with one error "failed to draft" after the first tokens of their requests
//           alone, C completes with the tokens of C alone and its top-4 probabilities within 1e-6 of C alone (not bit-equal at its last
//           token: the cleanup of A and B changes the cells next to C's; the bits are printed), the next request of A gives the tokens
//           of A alone. The same requests without the hook give C's tokens and probabilities of C alone as bits. An attempt whose
//           records do not show C in that step is not judged and runs again (at most 4); a failed check of any attempt stands.
//           Must-PASS control: the same requests with p-min 0.95 and no hook end without an error and draft fewer tokens than with
//           p-min 0 (the run without the hook)
//   fail-draft-split: the same with one KV stream per slot (kv_unified off, 2 slots, the split layout of the scheduler-only arm): A
//           (slot 0, the batch's slot) is the only owner of the failing call (LLAMA_TEST_DRAFT_FAIL=1:0) and ends with "failed to
//           draft", C (slot 1, n_predict 6) completes with the tokens and the top-4 probabilities (as bits) of C alone and takes the
//           batch's slot
//   draft-full: one KV cache, 3 slots, no prompt cache (an idle state stays in its slot): K (slot 0) completes and keeps its state, then
//           A (slot 1, temperature 0) and B (slot 2, temperature 0.6, seed 7) generate 12 tokens with top-4 probabilities. Room: no hook.
//           Idle slot: the hook LLAMA_TEST_DRAFT_FULL=1:1,2 (with LLAMA_TEST_FLAG=1) makes the first draft call of A and B at step 1
//           return 1 without decoding; K is purged and the same rows are decoded again: A and B give the tokens and drafted token counts
//           of the run with room, their top-4 probabilities within 1e-6 (not bits: K's cleared cells change the placement), and the
//           debug lines of their draft samples (candidate, position, token, probability to 3 decimals) are the lines of the run with
//           room (no sample added); with LLAMA_TEST_FLAG=1 the rows decoded again hash as the rows of the first attempt, and per draft
//           call of A and B the drafter's count of samples and proposal equal the run with room (its probabilities after the eviction
//           are printed, not checked); K's next request reuses no token. No idle slot (K not sent): A and B each end with "failed to draft".
//           Each attempt is JUDGED (the hook fired once), INELIGIBLE (its log shows no hook) or INVALID (no log up to its marker); the
//           checks that do not need the hook are judged in every attempt; the first JUDGED attempt ends the arm; none of 4 = INVALID
//   draft-decline: the pause of a draft call without room is declined (one KV cache, 3 slots, K idle on slot 0, the hook
//           LLAMA_TEST_DRAFT_FULL=1:1,2 for the first draft call of A (slot 1) and B (slot 2) at step 1; LLAMA_TEST_FLAG=1):
//           terminate: LLAMA_TEST_PAUSE_DECLINE=terminate - A and B each end with one error "failed to draft", nothing is cleared or
//                      decoded again, the loop ends without an exception;
//           throw:     LLAMA_TEST_PAUSE_DECLINE=throw (a METRICS task of the worker throws) - A and B each end with one error "failed to
//                      draft" before the exception of the worker goes on ("pre_decode() failed: ..." once), the server answers the next
//                      request;
//           fatal:     LLAMA_TEST_DRAFT_FAIL=1:1,2 and LLAMA_TEST_DFS_THROW=1 (a throw after the first error was enqueued) - A ends
//                      with one error, B gets none, the loop ends with the fatal error of that throw;
//           fatal2:    throw and LLAMA_TEST_DFS_THROW=1 - as fatal, the fatal error keeps the exception of the worker as the first one;
//           fatal-send: LLAMA_TEST_DRAFT_FAIL=1:1,2 and LLAMA_TEST_DFS_THROW=send (a throw where the first error is sent, before it is
//                      enqueued) - A and B get no error and no result, the loop ends with the fatal error. The fatal line of the
//                      server names the slots whose error was enqueued, the ones without a reader (the send returned, the result
//                      queue did not take the error), whose send threw and the ones released without one.
//           fatal-noreader: as fatal, but the waiting id of A is removed from the result queue right after A is posted (a reader that
//                      unregistered; no cancel): the error of A is sent (one error line) and not enqueued, so the throw comes after
//                      the error of B - A gets no result, B one error, the fatal line names A as "no reader" and B as enqueued.
//           The count of errors per request is the count of the server's "task id = N, error: " lines. An attempt whose fault hook did
//           not fire is INELIGIBLE, one without its log INVALID; none of 4 judged = INVALID
//   unusable: (needs LLAMA_TEST_FLAG=1 for nothing; the hook is the library's test_refuse_seq_rm() of a qwen4exp memory) A (slot 0) and
//           B (slot 1) generate 40 tokens each; once both sent 2 tokens the abort callbacks of the target and of the draft context make
//           ONE call fail (it aborts) while the memory of that context refuses every removal, so the cleanup of the failed call cannot
//           remove its owner and the context is unusable (llama_context_usable). Arms (LLAMA_TEST_SCHED_UNUSABLE=<arm>: that one only):
//             target: a decode call of the target (its seq 0 two positions past the arming);
//             mirror: the MTP mirror of a decode call (a draft-context call whose seq 0 ends where the target's ends);
//             draft:  a draft call (a draft-context call whose seq 0 ends past the target's).
//           Each arm: the hook fired once and the cleanup met the refusal (else INVALID); that context is unusable, the other usable; A
//           and B each end with one error "the <target|draft> context is unusable after a failed call, the server stops" and no other
//           error ("Compute error.", "failed to draft", "failed to process speculative batch"); one server line "<where>: <that error>;
//           errors enqueued for slots 0 1, no reader for slots (none), without an error: (none)"; the loop ends with "<that error>
//           (<where>)"; then a next request gets no result (the server serves nothing on that context)
//   unusable-exc: (sets --sched-invariant itself; the qwen4exp scheduler-only arm, which refuses an eval callback) the unusable target arm
//           with an exception instead of a returned status, next to a request that is not in the call: A (slot 0) and B (slot 1) generate
//           40 tokens each; once both sent 2 tokens C (slot 2, 160 tokens) is sent, and in the target call of the generated rows of A and
//           B while C is in its prompt (C's rows are in calls of their own) the log callback sets the memory of the target to refuse every
//           removal and throws a std::exception out of the ubatch (at the line of LLAMA_GRAPH_RESULT_DEBUG=1, after the memory placed it):
//           the cleanup of the failed call cannot remove its owner, the context is unusable and the call rethrows the exception. A, B and
//           C each end with one error "the target context is unusable after a failed call, the server stops" (not "decode() failed: ...",
//           the error of a call that threw on a usable context); one server line "a decode call of the target: <that error>; errors
//           enqueued for slots 0 1 2, no reader for slots (none), without an error: (none) (first exception: <the exception>)"; the loop
//           ends with "<that error> (a decode call of the target)"; no removal on the memory of the target after the cleanup of the call
//           (no slot is released or cleared on that context, the server does not abort); the draft context stays usable; a next request
//           gets no result. The hook fired once in such a call and the library logged the unusable context, else INVALID
//   unusable-exc-mirror: as unusable-exc for the MTP mirror of that call: the log callback sets the memory of the draft context to refuse
//           every removal and throws a std::exception out of a mirror ubatch of the generated rows of A and B (C in its prompt). The
//           handler of the mirror call keeps the exception: A, B and C each end with one error "the draft context is unusable after a
//           failed call, the server stops"; one server line "the MTP mirror of a decode call: <that error>; errors enqueued for slots 0 1
//           2, no reader for slots (none), without an error: (none) (first exception: <the exception>)"; the loop ends with "<that error>
//           (the MTP mirror of a decode call)"; no removal on the memory of the draft context after the cleanup of the call; the target
//           context stays usable; a next request gets no result
//   nonstd-exc: (sets --sched-invariant itself) arms target, mirror and draft: as unusable-exc, but the throw is not derived from
//           std::exception and no memory refuses a removal; out of a ubatch of the target call of the generated rows of A and B, of its
//           MTP mirror or of a draft call of A and B (rows after the ones of the target), while C is in its prompt. The handler of that
//           call takes it as a failure of the call: A and B each end with one error ("decode() failed: unknown exception", "failed to
//           process speculative batch", "failed to draft"), C (connected, not in the call) completes with its 4 tokens and no error, the
//           tokens of its prompt alone afterwards (no prompt cache); the loop goes on; both contexts stay usable; one line of the handler
//           of the call, none of a handler of the whole step (update_slots: decode(), pre_decode(), post_decode()). The hook fired once
//           in such a call, else INVALID
//   dual-exc: (sets --sched-invariant itself; needs LLAMA_TEST_FLAG=1 for the server hook LLAMA_TEST_WORKER_THROW=1, which the case sets:
//           the first METRICS task that the worker takes while the loop yields throws) an exception of the call and one of a task of
//           the worker in the same yield. Arms target-stop and mirror-stop as unusable-exc and unusable-exc-mirror, arms target and
//           mirror the same calls with usable contexts (no memory refuses a removal); before the throw out of the ubatch the log
//           callback posts a METRICS task and waits until the worker stopped on its exception (at most 500 waits of 10 ms). The
//           exception of the call is the first one, the one of the worker is logged and goes on after the slots of the call got their
//           errors. Stop arms: A, B and C each end with the error of the stop, one stop line from the call with "(first exception: <the
//           exception of the call>)", the loop ends with "<that error> (<the call>)", a next request gets no result, no removal on the
//           memory of that context after the cleanup of the call. Usable arms: A and B each end with the error of the call ("decode()
//           failed: <the exception>", "failed to process speculative batch"), C (connected, not in the call) with "decode() failed:
//           <the exception of the worker>" from the handler of the step, the loop goes on and C's prompt alone completes afterwards.
//           Each arm: one line of the handler of the call naming the exception of the worker; one error line per request. The hook
//           fired once and the worker stopped before the throw, else INVALID
//   diag-exc: (sets --sched-invariant itself; needs LLAMA_TEST_FLAG=1 for the server hooks LLAMA_TEST_DIAG_THROW=<target|mirror> and
//           LLAMA_TEST_WORKER_THROW=1, which the case sets) the arms of dual-exc, each without and with the task of the worker that
//           throws (target-stop, mirror-stop, target, mirror, then the same with "-worker"; LLAMA_TEST_SCHED_DIAG=<arm>: that one only),
//           and every diagnostic of the handler of the call that threw (its lines, the text of its error) throws std::bad_alloc. The
//           exception kept by the handler still decides: the call fails, it is never taken as a success. Every arm: no decode call after
//           the throw holds a row of A or B; no line of the handler of the call (neither its own line nor the one naming the exception
//           of the worker) and the hook threw in a diagnostic of that handler, except in target-stop, where no diagnostic comes before
//           the stop; one error line per request that ends with an error. Stop arms: A, B and C each end with the error of the stop, one
//           stop line from the call with "(first exception: <the exception of the call>)" written before any diagnostic of the handler,
//           the loop ends with "<that error> (<the call>)", a next request gets no result, no removal on the memory of that context
//           after the cleanup of the call. Usable arms: A and B each end with the error of the call (the target's fixed text "decode()
//           failed", the mirror's "failed to process speculative batch") as the requests of the failed call; C (connected, not in the
//           call) completes with its 4 tokens, or with the worker's task: ends with "decode() failed: <the exception of the worker>"
//           from the handler of the step (one line); the loop goes on and C's prompt alone completes afterwards. The hooks were read
//           when the server loaded, the hook of the call fired once (and the worker stopped before the throw), else INVALID
//   abort-evict: (sets --sched-invariant itself: without it an aborted call ends every request) an aborted call next to the prompt
//           cache (--cache-ram, --slot-select-reuse, 3 slots): K (slot 0) completes and keeps its state, A (slot 1) starts (K's idle
//           state goes to the prompt cache) and generates, B (slot 2) prompts; the abort callback of the target stops the ubatch that
//           gives B a row at position 16 or later (B's prompt call: B's rows only). B ends with "Decode aborted.", A completes with the
//           tokens of A alone. Then K's next request starts: the idle state of A (slot 1) is saved to the prompt cache, nothing of B
//           (its state was cleared with its failure); it loads K's state from the cache and gives the tokens of that request alone; B's
//           next request (slot 2) loads no state and gives the tokens of B alone
//   group-dnp: (LLAMA_TEST_FLAG=1) a dependent non-participant of a failed draft call next to an unrelated live request: C (slot 0)
//           generates, then P (slot 1) with n_cmpl 2 (its child Q gets slot 2; one reader each); every draft of C and Q takes the p-min
//           exit at draft step 0 (LLAMA_TEST_DRAFT_PMIN=0:0,2:0), so the draft call at step 1 holds P alone, and it fails
//           (LLAMA_TEST_DRAFT_FAIL=1:1). P ends with one error "failed to draft", Q - not in the call, in P's group - with one error
//           "failed to draft" (named as a member of the failed group), C - not in the call, not in the group - completes with the
//           tokens of C alone and no error. An attempt whose hook did not fire once on a call of P alone is INELIGIBLE, one without its
//           log INVALID; none of 4 judged = INVALID
//   capacity: an idle state next to a new request in the test shape (one KV cache, --slot-select-reuse, --cache-ram with the
//           default --cache-idle-slots, every request drafting): K (slot 0, 100 tokens) completes its 4 tokens and keeps its state; B
//           (slot 1) sends a prompt that would leave 1 free cell next to K's state. Starting B saves K's idle state to the prompt cache
//           (one save) and clears it, B's calls are recorded and none finds no room, B completes its 20 tokens with drafts, K's next
//           request loads its state from the prompt cache. (A state that becomes idle while another request runs stays in the cache
//           until a new task starts: verify-full is that shape, where the draft call is the first call without room.)
//   replay: (sets --sched-invariant itself, on or off per arm) a configuration in which a partial acceptance restores the speculative
//           checkpoint and decodes the kept tokens again: ngram-simple drafts of 5 before draft-mtp n-max 0 (the target keeps no
//           recurrent-state snapshots, its memory removes whole sequences only), and ngram-simple drafts of 5 before draft-mtp n-max 3
//           (longer than the 3 snapshots). Under --sched-invariant the start refuses each with the named error and the test shape (draft-mtp n-max 3)
//           starts; without the switch both start. The counter line of a request ("draft replays = R of P verify steps with a partial
//           acceptance"): test shape under the switch 0 of P > 0; without snapshots and without the switch R = P > 0.
//           draft-mtp n-max 0 alone (no snapshots) starts with and without the switch and drafts nothing (no draft token, no verify
//           step, no counter line in a request of 40 tokens); ngram-simple with an m-gram (5) shorter than its n-gram (6) never drafts, so
//           before draft-mtp n-max 3 it starts under the switch and a request shows 0 replays of P > 0. The dispatcher does not ask an
//           implementation with n_max 0 for a draft: in the statistics line of the request (#calls(b,g,a), trace level) draft-mtp n-max 0
//           alone has g = 0 and ngram-simple with the short m-gram g = 0 while draft-mtp after it has g > 0; the test shape has g > 0
//           (a missing statistics line fails)
//   witness: the server prints its parsed speculative settings once, when the first load succeeded ("speculative settings: types = ..,
//           n_max = .., p_min = .., shortlist_n = .., sched_invariant = .., shortlist_kept = .."): each field is read back and must be the
//           value of the start (p_min to the float). Starts: the switch on and off set by hand, a p_min of 0.0004, the switch from the
//           command line (--sched-invariant / --no-sched-invariant); a start that the replay check refuses and one that fails later (a
//           chat template that does not parse) print no line. The line "slot save path: empty (slot save / restore off)" or
//           "slot save path: "<dir>/" (slot save / restore on)": empty without --slot-save-path, the directory with --slot-save-path DIR and
//           with LLAMA_ARG_SLOT_SAVE_PATH=DIR (both through the argument parser), none for a start that failed
//   busy:   the busy-wall counters of a server context (two slots): A alone (n_predict 20), then A and B that generate at the same time
//           (n_predict 60 each). Read by a metrics task: after A alone the steps with >= 1 active slot took > 0 s, none began with >= 2
//           generating slots, the decode calls took > 0 s; after A and B the steps with >= 2 generating slots took > 0 s, no counter went
//           down, and the /metrics text has the three counters with these values. In the server log: one line "busy wall so far: ..." per
//           request that generated tokens (3), not going down, the first with 0.000 s with >= 2 generating slots, and one line "busy wall
//           at the end: ..." when the server context goes away: not below the last metrics read, and (all steps ended) >= 2 generating and
//           decode not more than >= 1 active
//   fail-exc: (the qwen35moe MTP model of LLAMA_TEST_SCHED_OTHER_MODEL: the qwen4exp scheduler-only arm refuses an eval callback) an
//           exception out of the target call of the generated rows of A (slot 0) and B (slot 1): an eval callback throws in the ubatch of
//           B once its rows are in the memory, the memory removes the owners of that ubatch (all of a recurrent sequence); C (slot 2)
//           prompts in calls of its own. Under --sched-invariant (set by the case) A and B, the owners of the call, end with one error
//           "decode() failed: ..." after the first tokens of their requests alone, C completes with the tokens of C alone and prompted
//           after the failed call; the next request of B and of A on its slot (prompt cache on) reuses no token and gives the tokens of
//           the request alone (no abort of the process); the server answers the next request
//   fail-exc-off: the same without --sched-invariant and without C: A and B end with that error, the next requests as above
//   fail-exc-mirror: fail-exc with the exception in the MTP mirror of the call (the draft ubatch of B once the target holds its rows):
//           A and B end with "failed to process speculative batch", C and the next requests as in fail-exc
//   fail-draft-exc: (the qwen35moe model, --sched-invariant) the eval callback throws in the draft decode call at draft step 1 of A and B
//           while C prompts (C does not draft): the call is a failed draft call, A and B end with one error "failed to draft",
//           C completes with the tokens of C alone; then D (slot 2) generates with drafts, and the next request of A and of B on its
//           slot gives the tokens of the request alone (no draft of an ended request is made or reused)
//   abort-off: abort without --sched-invariant: one target decode call is aborted (ret 2) while A generates and B processes its
//           prompt: both end with "Decode aborted." (no retry of the same rows), the next request of each on its slot reuses no
//           token and gives the tokens of the request alone
//   group-full: (--sched-invariant, no speculative decoding, --ctx-exceed-fail-one, one KV cache) P (n_cmpl 2, slots 0 and 1) and U
//           (slot 2) generate until the cache is full in their generated call, whose first slot is P's: P and its child each end with
//           one error "Context size has been exceeded.", U completes with the tokens of U alone, the server answers the next request
//   fail-draft-off: without --sched-invariant a draft decode call of A (slot 0, alone) fails at draft step 1 (LLAMA_TEST_DRAFT_FAIL=1:0
//           with LLAMA_TEST_FLAG=1): A completes with the tokens of A alone, one log line "it drafts no more and its draft memory is
//           cleared (empty)", no draft of A after the server's line about the failed call (any text that starts "a draft decode call of
//           this request failed", so a server that drafts again shows it with a count; the drafter's LLAMA_TEST_FLAG line per drafted
//           sequence), and the next request of A on its slot reuses no token and gives the tokens of A alone
//           LLAMA_TEST_DRAFT_FULL at step 0 or 1, or one free cell in shared KV: only this draft is lost, the next request reuses
//           the prefix, and both the target and the draft have one cell per position after the append.
//   fail-rep: (--sched-invariant) A (slot 0) and B (slot 1) start together; the test hook LLAMA_TEST_BATCH_THROW=0 (with LLAMA_TEST_FLAG=1)
//           throws once when A joins the batch as a generating slot, after A became the slot of the batch settings: A ends with one error
//           "got exception: ...", one log line says that slot 0 of the batch settings ended, B completes with the tokens of B alone, the
//           next request of A on its slot reuses no token and gives the tokens of A alone, the server answers the next request
//   fail-rep-group: (--sched-invariant) P (n_cmpl 2, slots 0 and 1) and U (slot 2, a longer prompt) start together; the hook throws for
//           the child (slot 1): P and its child end with one error each, the parent was the slot of the batch settings (one log line), U
//           completes with the tokens of U alone, the server answers the next request
//   fail-rep-alone: (without --sched-invariant) A alone; the hook throws for A: A ends with one error, the batch has no slot left (one
//           log line), the next request of A on its slot reuses no token and gives the tokens of A alone
//           (fail-rep*: the log is read after the last response of the case, which the server sends in a later step than the failure: the
//           line about the slot of the batch settings is logged in the step of the failure, after the error of the failed request)
//   alora-fail: (--sched-invariant) an aLoRA adapter of rank 4 on output.weight (written by the test for the architecture of the model,
//           invoked by two tokens of the test; loaded with scale 0) changes the tokens of X (X with it vs X without it). X (slot 0, the
//           adapter asked, 16 tokens before the invocation, none cached) and Y (slot 1, no adapter) start together; the test hook
//           LLAMA_TEST_PROMPT_FAIL=0 (with LLAMA_TEST_FLAG=1) fails X at the mtmd step of its prompt, after X turned its adapter off for its
//           tokens before the invocation (log lines in this order), so Y becomes the slot of the batch settings: X ends with "failed to
//           process mtmd chunk", Y completes with the tokens of Y alone, no line re-enables an adapter (only the slot that turned it off
//           gets its scale back), the next request of X on its slot reuses no token and gives the tokens of X alone
//   alora-live: (--sched-invariant) adapters of rank 4 on weights of the first layer (blk.0 attn_qkv, ssm_out, ffn_up_shexp: the state of
//           the prompt rows): 0 an aLoRA, 1 a plain LoRA with the same weights (both loaded with scale 0); streamed with the top-4
//           probabilities, a result is its tokens and the bits of their probabilities. Computing the tokens before the invocation with the
//           adapter changes X (X with 0 vs X with 1). G (slot 0, adapter 0, the invocation first) generates 64 tokens; X (slot 1, adapter 0,
//           16 tokens before the invocation) is sent once G generated a token: X turns its adapter off for those tokens and does not share a
//           batch with G, whose adapter is on (X starting before the end of G is checked in the log, else INVALID): G and X complete with the
//           result of each alone.
//           LLAMA_TEST_SCHED_WRITE_ALORA=<path> with LLAMA_TEST_SCHED_ALORA_INV=<t>,<t>... writes the aLoRA of this case for -m and exits
// A scheduler-only fixture: the output names the condition (the CPU, GGML_DISABLE_CUDA, the model, the switch); it says nothing about a
// GPU or about a CPU fallback of a running server.
// LLAMA_TEST_SCHED_GPU=1 (exactly "1", acts only with LLAMA_TEST_FLAG=1, else ignored with a line that says so): the class-F repeat on a
// gfx1103 device with a real qwen4exp model (-ngl, -fa, -ctk / -ctv of the command line kept, the server contexts are not forced to the
// CPU, the fit is off as on the CPU); every server of the process then binds the witness and route lines of its contexts
// (tests/qwen4-gate-lines.h: the on arm, the off arm with GGML_KPERF_OFF=qwen4.qsa_tok), and restore runs its unified layout only
// (n_stream > 1 is refused under --sched-invariant);
// only the cases that write no file of the model run (restore-xslot, fail-tail, fail-group: their abort callback acts on a device
// context through the per-ubatch poll of the library).
// LLAMA_TEST_SCHED_CASES=name,... runs only these cases; an empty list or an unknown name fails (exit code 2). A case that makes no
// check fails (FAILED, exit code 1) unless it reported missing evidence (an INVALID line): then it is not judged, the run is INVALID
// (exit code 2) unless a check failed. reuse and restore run this test again in a process of their own (posix_spawn): where that does
// not exist (Windows) they are named as not supported and not run, and asking for them fails (exit code 2); Linux runs them always.
#include "arg.h"
#include "common.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "log.h"
#include "speculative.h"

#include "server-context.h"
#include "server-decision.h"
#include "server-schema.h"
#include "server-slot-sched.h"
#include "server-task.h"

#include "qwen4-gate-lines.h"

// the test hook of the qwen4exp memory that refuses every removal (unusable)
#include "../src/llama-memory-hybrid-idx.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <climits>
#include <condition_variable>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char ** environ;
#endif

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

static int n_fail    = 0;
static int n_checks  = 0;
static int n_invalid = 0;

static void check(bool ok, const std::string & what) {
    printf("%s: %s\n", ok ? "OK  " : "FAIL", what.c_str());
    n_checks++;
    fflush(stdout); // the checks so far stay in the output when the process aborts
    if (!ok) {
        n_fail++;
    }
}

// missing evidence: no claim is judged from it (the test ends INVALID, rc 2, unless a check failed)
static void invalid(const std::string & what) {
    printf("INVALID: %s\n", what.c_str());
    fflush(stdout);
    n_invalid++;
}

// LLAMA_TEST_SCHED_GPU=1 with LLAMA_TEST_FLAG=1: the server contexts keep the devices of the command line (read once; a value that does
// not act is named once)
static bool sched_gpu() {
    static const bool on = [] {
        const char * gpu  = getenv("LLAMA_TEST_SCHED_GPU");
        const char * flag = getenv("LLAMA_TEST_FLAG");
        if (gpu == nullptr) {
            return false;
        }
        if (strcmp(gpu, "1") != 0) {
            printf("LLAMA_TEST_SCHED_GPU=%s is ignored: only the value 1 acts\n", gpu);
            return false;
        }
        if (flag == nullptr || strcmp(flag, "1") != 0) {
            printf("LLAMA_TEST_SCHED_GPU=1 is ignored without LLAMA_TEST_FLAG=1\n");
            return false;
        }
        return true;
    }();
    return on;
}

// setenv / unsetenv (MSVC: _putenv_s, an empty value removes the variable)
static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

// token ids away from the control tokens at both ends of the small vocabulary of a generated test model
static llama_tokens make_tokens(int n, int seed, int n_vocab) {
    const int lo   = std::min(20, n_vocab / 4);
    const int span = n_vocab - 2*lo;

    llama_tokens res(n);
    for (int i = 0; i < n; i++) {
        res[i] = (llama_token) ((1000 + (int64_t) seed * 7919 + (int64_t) i * 104729) % span + lo);
    }
    return res;
}

//
// the ubatches of LLAMA_BATCH_DEBUG=1
//

struct ub_row {
    int       seq;
    llama_pos pos;
};

// the context whose abort callback the library polled in the decode call of a record, see bind_call()
enum ub_role { UB_ROLE_NONE, UB_ROLE_TARGET, UB_ROLE_DRAFT };

struct ub_rec {
    bool    input  = false; // the input batch of a decode call, not a ubatch
    bool    draft  = false; // a call or ubatch of the draft context: it has host states, or bind_call() bound it to the draft context
    bool    state  = false; // LLAMA_BATCH_DEBUG prints h rows of the target as host states (embd_state / embd_row)
    ub_role role   = UB_ROLE_NONE;
    bool    fault  = false; // the input batch of the call that the fault stopped, see bind_call()
    bool    failed = false; // an input batch whose call found no memory slot (rc 1): none of its rows was decoded
    std::vector<ub_row> rows;
};

static std::mutex          g_log_mutex;
static std::vector<ub_rec> g_ubatches;
static std::string         g_log_line;

//
// fault injection: the abort callbacks of the target and of the draft context stop the decode call whose input batch holds the row
// (seq, pos) of g_fault. In the same way g_hold_at holds the server in the target call whose input batch holds a row (seq, >= pos)
// until the test releases it with set_hold_at(-1, 0): requests posted meanwhile start in the next step.
//
// The callbacks also say which context decoded a call (bind_call()): the library polls the abort callback of a context only inside a
// decode call of that context, on the thread of the server, after the call logged its input batch and its split (LLAMA_BATCH_DEBUG):
// a device context polls it before each ubatch, the CPU backend after each node, the update of the memory of the call is inside the
// call too. So at a poll the last input record and the ubatch records after it are the call of the polled context. The first poll of
// the call binds them to the role of that context (abort_tgt the target, abort_dft the draft context) and checks the fault and the
// hold once against the rows of the input batch; every later poll of the call (another ubatch, a split logged again after a retry, a
// backend that polls per node) finds them bound to the same role. The draft flag of a record does not depend on the form of its h
// rows: on a device the MTP mirror gets the h rows of the target as device rows, which LLAMA_BATCH_DEBUG does not print as states.
// A record bound to both roles, a target call with host states, or on the CPU (no device rows) a draft call without them is a
// conflict, counted in g_bind (the cases that read the binding report it as missing evidence).
//

struct fault_spec {
    bool      draft    = false; // the call of the draft context (the MTP mirror of a target call), else the target
    int       seq      = -1;    // -1: none
    llama_pos pos      = -1;
    bool      at_least = false; // a row of seq at pos or later, else at pos
};

static fault_spec        g_fault;   // under g_log_mutex
static fault_spec        g_hold_at; // under g_log_mutex
static std::atomic<int>  g_n_fired(0);
static std::atomic<bool> g_hold(false);
static std::atomic<bool> g_holding(false);

// the calls bound by bind_call() since the last take_bind_stats() (under g_log_mutex)
struct bind_stats {
    int         n_target    = 0; // input records bound to the target
    int         n_draft     = 0; // input records bound to the draft context
    int         n_dev_rows  = 0; // of them: bound to the draft context without host states (h rows on the device)
    int         n_conflicts = 0;
    std::string first;           // the first conflict
    ub_role     fault_role  = UB_ROLE_NONE; // the context of the call that the fault stopped (none: no fault fired)
    bool        fault_dev   = false;        // that call is a draft call without host states (its h rows on the device)
};
static bind_stats g_bind;

static void bind_conflict(const ub_rec & r, const char * what) {
    g_bind.n_conflicts++;
    if (g_bind.first.empty()) {
        g_bind.first = string_format("%s %s with %zu rows", r.input ? "call" : "ubatch", what, r.rows.size());
        if (!r.rows.empty()) {
            g_bind.first += string_format(" from s%d:%d", r.rows[0].seq, r.rows[0].pos);
        }
    }
}

// a poll of the abort callback of the context of role: binds the call (see above); true if the fault stops this call (on the first
// poll of the call; the caller returns true at once)
static bool bind_call(ub_role role) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    size_t i = g_ubatches.size();
    while (i > 0 && !g_ubatches[i - 1].input) {
        i--;
    }
    if (i == 0) {
        return false; // the records of the call were taken (take_ubatches()) after it logged its input batch
    }
    ub_rec & call = g_ubatches[i - 1];
    if (call.role == role) {
        // a later poll of a bound call: only the ubatch records that the call logged after its first poll are new
        for (size_t j = i; j < g_ubatches.size(); j++) {
            if (g_ubatches[j].role == UB_ROLE_NONE) {
                g_ubatches[j].role  = role;
                g_ubatches[j].draft = g_ubatches[j].draft || role == UB_ROLE_DRAFT;
            }
        }
        return false;
    }
    const bool first = call.role == UB_ROLE_NONE;
    for (size_t j = i - 1; j < g_ubatches.size(); j++) {
        ub_rec & r = g_ubatches[j];
        if (r.role != UB_ROLE_NONE) {
            if (r.role != role) {
                bind_conflict(r, "polled by the abort callbacks of both contexts");
            }
            continue;
        }
        r.role = role;
        if (role == UB_ROLE_TARGET && r.state) {
            bind_conflict(r, "of the target with host states");
        }
        if (role == UB_ROLE_DRAFT && !r.state && !sched_gpu()) {
            bind_conflict(r, "of the draft context without host states on the CPU");
        }
        r.draft = r.draft || role == UB_ROLE_DRAFT;
    }
    if (!first) {
        return false;
    }
    (role == UB_ROLE_DRAFT ? g_bind.n_draft : g_bind.n_target)++;
    g_bind.n_dev_rows += role == UB_ROLE_DRAFT && !call.state;
    bool fire = false;
    for (const auto & r : call.rows) {
        if (g_fault.seq >= 0 && (role == UB_ROLE_DRAFT) == g_fault.draft && r.seq == g_fault.seq && (g_fault.at_least ? r.pos >= g_fault.pos : r.pos == g_fault.pos)) {
            call.fault  = true;
            fire        = true;
            g_fault.seq = -1;
        }
        if (g_hold_at.seq >= 0 && role == UB_ROLE_TARGET && r.seq == g_hold_at.seq && r.pos >= g_hold_at.pos) {
            g_hold = true;
            g_hold_at.seq = -1;
        }
    }
    if (fire) {
        g_bind.fault_role = role;
        g_bind.fault_dev  = role == UB_ROLE_DRAFT && !call.state;
    }
    return fire;
}

static bind_stats take_bind_stats() {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    bind_stats res = g_bind;
    g_bind = bind_stats();
    return res;
}

static void hold_point() {
    if (g_hold) {
        g_holding = true;
        while (g_hold) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        g_holding = false;
    }
}

// bind_call() takes and releases g_log_mutex: the hold waits without it
static bool abort_tgt(void * /*data*/) {
    const bool fire = bind_call(UB_ROLE_TARGET);
    hold_point();
    if (fire) {
        g_n_fired++;
        return true;
    }
    return false;
}

static bool abort_dft(void * /*data*/) {
    if (bind_call(UB_ROLE_DRAFT)) {
        g_n_fired++;
        return true;
    }
    return false;
}

static void set_fault(bool draft, int seq, llama_pos pos, bool at_least = false) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    g_fault = { draft, seq, pos, at_least };
    g_n_fired  = 0;
}

// arms the hold (seq >= 0); set_hold_at(-1, 0) releases the server and disarms the hold under the mutex of bind_call(): after a wait
// that timed out (wait_holding() false) a later target call cannot hold the server with nobody left to release it
static void set_hold_at(int seq, llama_pos pos) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    g_hold_at = { false, seq, pos, true };
    g_hold    = false;
}

// the abort callbacks of the target and of the draft context, see test_server::start()
static void set_abort_callbacks(server_context & ctx) {
    llama_set_abort_callback(ctx.get_llama_context(), abort_tgt, nullptr);
    if (ctx.get_llama_context_dft()) {
        llama_set_abort_callback(ctx.get_llama_context_dft(), abort_dft, nullptr);
    }
}

// waits until the server holds in a target call, false after 30 s; the caller releases it with set_hold_at(-1, 0) either way
static bool wait_holding() {
    for (int i = 0; i < 30000 && !g_holding; i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return g_holding;
}

// the input batches that llama_batch_allocr refused for inconsistent sequence positions
static std::atomic<int> g_n_pos_err(0);

// the reasons of the library's "error loading sequence state file: <reason>" lines (under g_log_mutex)
static std::vector<std::string> g_state_load_errs;

static std::vector<std::string> take_state_load_errs() {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    std::vector<std::string> res;
    res.swap(g_state_load_errs);
    return res;
}

// unusable-exc, unusable-exc-mirror, nonstd-exc: an exception out of a ubatch of one call of the generated rows of A (seq 0) and B (seq 1)
// while C (seq 2) is in its prompt: the target call, its MTP mirror (rows that the target holds) or a draft call (rows after the ones of
// the target). The qwen4exp scheduler-only arm refuses an eval callback, so the log callback throws, at the line that a graph result
// with LLAMA_GRAPH_RESULT_DEBUG=1 logs in each ubatch after the memory placed it; before, with refuse, it sets the memory of the context
// of the call to refuse every removal. The call is the last input batch logged (on the thread of the server); its rows and C's are read
// under g_log_mutex
// dual-exc uses the same hook, with a task of the worker that throws first (ux_worker_throw)
enum ux_call { UX_TARGET, UX_MIRROR, UX_DRAFT };

// a throw not derived from std::exception
struct ux_nonstd_exc {
    const char * what;
};

struct unusable_exc_hook {
    std::atomic<bool>         armed{false};
    std::atomic<int>          fired{0};
    ux_call                   kind         = UX_TARGET;
    bool                      refuse       = true;    // the memory of the context of the call refuses every removal from the fire
    bool                      nonstd       = false;   // the throw is a ux_nonstd_exc, else a std::runtime_error
    const char *              what         = "";      // the text of the throw
    bool                      throw_now    = false;   // the log callback throws after the line
    llama_context *           ctx_tgt      = nullptr;
    llama_context *           ctx_dft      = nullptr;
    llama_pos                 n_gen0       = 0;       // the first generated position of A and B (their prompt length)
    llama_pos                 n_c          = 0;       // the prompt length of C
    llama_pos                 pos_c        = -1;      // the last position of C in the target at the fire
    std::string               call;                   // the rows of the call at the fire
    llama_memory_hybrid_idx * mem          = nullptr; // the memory that refuses (set at the fire)
    int                       rm_at_poison = -1;      // the removals of mem when the library logged that the context is unusable
    bool                      worker       = false;   // dual-exc: a task of the worker throws before the throw (see ux_worker_throw)
    server_queue *            queue        = nullptr; // the task queue of the server (set before its loop starts)
    std::atomic<int>          n_idle{0};              // the "idle" test points of the queue (the worker ended a yield)
    std::atomic<bool>         worker_stopped{false};  // the worker stopped before the throw
    size_t                    rec_fire     = SIZE_MAX; // diag-exc: the records (g_ubatches) logged before the fire
};
static unusable_exc_hook g_ux;
static const char * const k_ux_what     = "test log callback: an exception in a target ubatch";
static const char * const k_ux_what_mir = "test log callback: an exception in a mirror ubatch";

static void unusable_exc_line(const std::string & line) {
    if (g_ux.mem != nullptr && g_ux.rm_at_poison < 0 && line.find("could not be removed from the memory: the context is unusable") != std::string::npos) {
        g_ux.rm_at_poison = g_ux.mem->test_seq_rm_calls();
        return;
    }
    if (!g_ux.armed || line.find("can reuse graph = ") == std::string::npos) {
        return;
    }
    const ub_rec * call = nullptr;
    for (auto it = g_ubatches.rbegin(); it != g_ubatches.rend() && call == nullptr; ++it) {
        call = it->input ? &*it : nullptr;
    }
    if (call == nullptr || call->draft != (g_ux.kind != UX_TARGET)) {
        return;
    }
    llama_memory_t mem_tgt = llama_get_memory(g_ux.ctx_tgt);
    bool has_a = false;
    bool has_b = false;
    std::string rows;
    for (const auto & r : call->rows) {
        if ((r.seq != 0 && r.seq != 1) || r.pos < g_ux.n_gen0) {
            return;
        }
        // the mirror decodes rows that the target holds, a draft call the rows after them
        if (g_ux.kind != UX_TARGET && (r.pos <= llama_memory_seq_pos_max(mem_tgt, r.seq)) != (g_ux.kind == UX_MIRROR)) {
            return;
        }
        has_a = has_a || r.seq == 0;
        has_b = has_b || r.seq == 1;
        rows += string_format(" s%d:%d", r.seq, r.pos);
    }
    const llama_pos pc = llama_memory_seq_pos_max(mem_tgt, 2);
    if (!has_a || !has_b || pc < 0 || pc >= g_ux.n_c - 1) {
        return;
    }
    if (g_ux.refuse) {
        auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(g_ux.kind == UX_TARGET ? g_ux.ctx_tgt : g_ux.ctx_dft));
        if (mem == nullptr) {
            return; // no fire: the case is INVALID
        }
        mem->test_refuse_seq_rm(1);
        g_ux.mem = mem;
    }
    g_ux.pos_c     = pc;
    g_ux.call      = rows;
    g_ux.rec_fire  = g_ubatches.size();
    g_ux.armed     = false;
    g_ux.throw_now = true;
    g_ux.fired++;
}

// sets the hook for a case (under g_log_mutex), disarmed
static void unusable_exc_set(ux_call kind, bool refuse, bool nonstd, const char * what, llama_pos n_gen0, llama_pos n_c, bool worker = false) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    g_ux.armed        = false;
    g_ux.fired        = 0;
    g_ux.kind         = kind;
    g_ux.refuse       = refuse;
    g_ux.nonstd       = nonstd;
    g_ux.what         = what;
    g_ux.throw_now    = false;
    g_ux.ctx_tgt      = nullptr;
    g_ux.ctx_dft      = nullptr;
    g_ux.n_gen0       = n_gen0;
    g_ux.n_c          = n_c;
    g_ux.pos_c        = -1;
    g_ux.call.clear();
    g_ux.mem          = nullptr;
    g_ux.rm_at_poison = -1;
    g_ux.worker       = worker;
    g_ux.queue        = nullptr;
    g_ux.n_idle       = 0;
    g_ux.worker_stopped = false;
    g_ux.rec_fire     = SIZE_MAX;
}

// dual-exc: a METRICS task for the worker, which throws it (LLAMA_TEST_WORKER_THROW=1), then the wait until the worker stopped: its
// "idle" test point (inside the call of the yield only an exception of a task ends it), at most 500 waits of 10 ms. On the thread of the
// call, without g_log_mutex
static void ux_worker_throw() {
    const int n0 = g_ux.n_idle.load();
    server_task task(SERVER_TASK_TYPE_METRICS);
    task.id = g_ux.queue->get_new_id();
    g_ux.queue->post(std::move(task));
    for (int i = 0; i < 500 && g_ux.n_idle.load() == n0; i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    g_ux.worker_stopped = g_ux.n_idle.load() != n0;
}

static void log_line(const std::string & line) {
    unusable_exc_line(line);
    {
        const char * key = "error loading sequence state file: ";
        const size_t p   = line.find(key);
        if (p != std::string::npos) {
            g_state_load_errs.push_back(line.substr(p + strlen(key), line.find_last_not_of('\n') + 1 - p - strlen(key)));
        }
    }
    if (line.find("inconsistent sequence positions") != std::string::npos) {
        g_n_pos_err++;
    }
    if (line.find("added ubatch to split") != std::string::npos) {
        g_ubatches.emplace_back();
        return;
    }
    if (line.find("input batch info") != std::string::npos) {
        g_ubatches.emplace_back();
        g_ubatches.back().input = true;
        return;
    }
    // a split that found no room in the memory is not decoded: drop its ubatches (n tokens); a call that fails keeps its input batch,
    // marked failed (a retry after a cache optimization logs its ubatches again)
    for (const char * key : { "failed to find a memory slot for batch of size ", "retrying batch size " }) {
        const size_t p = line.find(key);
        if (p != std::string::npos) {
            int n = atoi(line.c_str() + p + strlen(key));
            while (n > 0 && !g_ubatches.empty() && !g_ubatches.back().input) {
                n -= (int) g_ubatches.back().rows.size();
                g_ubatches.pop_back();
            }
            if (key[0] == 'f' && !g_ubatches.empty() && g_ubatches.back().input) {
                g_ubatches.back().failed = true;
            }
            return;
        }
    }
    if (g_ubatches.empty()) {
        return;
    }
    auto & ub = g_ubatches.back();
    for (const char * key : { "embd_state = ", "embd_row   = " }) {
        const size_t p = line.find(key);
        if (p != std::string::npos) {
            const std::string v = line.substr(p + strlen(key));
            ub.state = ub.state || (v.rfind("(nil)", 0) != 0 && v.rfind("0x0\n", 0) != 0 && v.rfind("0\n", 0) != 0);
            ub.draft = ub.draft || ub.state;
        }
    }
    const size_t p_pos = line.rfind(", pos = ");
    const size_t p_seq = line.rfind("seq_id = [");
    if (p_pos != std::string::npos && p_seq != std::string::npos && p_seq > p_pos) {
        const llama_pos pos = atoi(line.c_str() + p_pos + 8);
        int seq = -1;
        for (size_t i = p_seq + 10; i < line.size() && line[i] != ']'; i++) {
            if (line[i] != '.') {
                seq = (int) (i - p_seq - 10);
                break;
            }
        }
        ub.rows.push_back({ seq, pos });
    }
}

// LLAMA_TEST_SCHED_GPU: the gate lines of the contexts of this process (under g_log_mutex)
static qwen4_gate_lines g_gate;

static void log_callback(ggml_log_level level, const char * text, void * /*user_data*/) {
    bool throw_now = false;
    {
        std::lock_guard<std::mutex> lock(g_log_mutex);
        g_gate.add(text);
        // a message can come in parts (GGML_LOG_LEVEL_CONT), a line ends with a newline
        g_log_line += text;
        size_t p;
        while ((p = g_log_line.find('\n')) != std::string::npos) {
            log_line(g_log_line.substr(0, p + 1));
            g_log_line.erase(0, p + 1);
        }
        if (level == GGML_LOG_LEVEL_ERROR) {
            fputs(text, stderr);
        }
        throw_now      = g_ux.throw_now;
        g_ux.throw_now = false;
    }
    // unusable-exc, unusable-exc-mirror, nonstd-exc, dual-exc: out of the library's log call of that line (the line is taken); dual-exc
    // first lets a task of the worker throw
    if (throw_now) {
        if (g_ux.worker) {
            ux_worker_throw();
        }
        if (g_ux.nonstd) {
            throw ux_nonstd_exc{ g_ux.what };
        }
        throw std::runtime_error(g_ux.what);
    }
}

// the ubatches logged since the last call, with the input batches of the decode calls if inputs, else the input batches go to calls
// (if given); LLAMA_TEST_SCHED_DUMP=FILE appends the ubatches to FILE
static std::vector<ub_rec> take_ubatches(const char * name = "", bool inputs = false, std::vector<ub_rec> * calls = nullptr) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    std::vector<ub_rec> res;
    for (auto & ub : g_ubatches) {
        if (inputs || !ub.input) {
            res.push_back(std::move(ub));
        } else if (calls) {
            calls->push_back(std::move(ub));
        }
    }
    g_ubatches.clear();

    if (const char * path = getenv("LLAMA_TEST_SCHED_DUMP")) {
        if (FILE * f = fopen(path, "a")) {
            fprintf(f, "== %s: %zu records\n", name, res.size());
            for (const auto & ub : res) {
                fprintf(f, "%s%s%s", ub.input ? "call " : "", ub.draft ? "draft " : "target", ub.fault ? " FAULT" : "");
                for (size_t i = 0; i < ub.rows.size(); ) {
                    size_t j = i + 1;
                    while (j < ub.rows.size() && ub.rows[j].seq == ub.rows[i].seq && ub.rows[j].pos == ub.rows[j - 1].pos + 1) {
                        j++;
                    }
                    fprintf(f, " s%d:%d+%zu", ub.rows[i].seq, ub.rows[i].pos, j - i);
                    i = j;
                }
                fprintf(f, "\n");
            }
            fclose(f);
        }
    }
    return res;
}

// the input batches of the decode calls and their ubatches logged since the last call
static std::vector<ub_rec> take_records() {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    std::vector<ub_rec> res = std::move(g_ubatches);
    g_ubatches.clear();
    return res;
}

// the calls that found no memory slot, in order: "draft" or "target" and the sequences with a row in it, e.g. "draft 0"
static std::vector<std::string> failed_calls(const std::vector<ub_rec> & calls) {
    std::vector<std::string> res;
    for (const auto & c : calls) {
        if (!c.input || !c.failed) {
            continue;
        }
        std::vector<int> seqs;
        for (const auto & r : c.rows) {
            if (std::find(seqs.begin(), seqs.end(), r.seq) == seqs.end()) {
                seqs.push_back(r.seq);
            }
        }
        std::sort(seqs.begin(), seqs.end());
        std::string s = c.draft ? "draft" : "target";
        for (int q : seqs) {
            s += " " + std::to_string(q);
        }
        res.push_back(s);
    }
    return res;
}

static std::string join(const std::vector<std::string> & v) {
    std::string res;
    for (const auto & s : v) {
        res += (res.empty() ? "" : ", ") + s;
    }
    return res.empty() ? "none" : res;
}

//
// the common log (LOG_*: the server and the drafter, at debug level) goes to a file only: LLAMA_TEST_SCHED_LOG, else in the temp directory
//

static std::string g_clog_path;
static size_t      g_clog_off = 0;

static int         g_clog_marker  = 0;
static std::string g_clog_prev;           // the marker of the last read
static bool        g_clog_prev_ok = true; // false: the last read did not find it, the next read starts after it

// the lines of the common log between the marker of the last call and the marker of this call: a marker line goes through the same
// logger and the file is read until it is there (the log worker writes in order, so every line before it is in the file). false when
// the marker is not there after 1000 waits of 10 ms (not a wall-clock bound), a read fails, or the marker of a failed last read is not
// before it: then no claim about the absence of a line holds (INVALID). A failed read does not move the start: the next read starts
// after its marker
static bool take_common_log(std::vector<std::string> & lines) {
    lines.clear();
    const std::string marker = string_format("test-server-sched: log marker %d\n", ++g_clog_marker);
    const std::string prev   = g_clog_prev_ok ? std::string() : g_clog_prev;
    g_clog_prev    = marker;
    g_clog_prev_ok = false;
    LOG_WRN("%s", marker.c_str());
    for (int i = 0; i < 1000; i++) {
        std::ifstream f(g_clog_path, std::ios::binary);
        if (!f) {
            return false;
        }
        f.seekg(0, std::ios::end);
        const std::streamoff end = f.tellg();
        if (end < 0 || (size_t) end < g_clog_off) {
            return false;
        }
        std::string text((size_t) end - g_clog_off, '\0');
        f.seekg((std::streamoff) g_clog_off);
        if (!f || !f.read(text.data(), (std::streamsize) text.size()) || (size_t) f.gcount() != text.size()) {
            return false;
        }
        const size_t p = text.find(marker);
        if (p != std::string::npos) {
            size_t b0 = 0;
            if (!prev.empty()) {
                const size_t q = text.find(prev);
                if (q == std::string::npos || q > p) {
                    return false;
                }
                b0 = q + prev.size();
            }
            // the lines before the line of the marker (it may have a prefix)
            const size_t nl = p == 0 ? std::string::npos : text.rfind('\n', p - 1);
            const size_t e0 = nl == std::string::npos ? 0 : nl + 1;
            while (b0 < e0) {
                const size_t e1 = text.find('\n', b0);
                lines.push_back(text.substr(b0, e1 - b0));
                b0 = e1 + 1;
            }
            g_clog_off += p + marker.size();
            g_clog_prev_ok = true;
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
}

// the common log of a case that reads it goes to a file of that case while the case runs (debug level, not on the console): the case
// sets the file and clears it at its end, as server_trace does (a file set for the whole run would end at the first server_trace)
static std::string              g_clog_base;  // LLAMA_TEST_SCHED_LOG, else a file in the temp directory: the case adds ".<case>"
static std::vector<std::string> g_clog_files; // the files written, removed at the end when all is OK

struct clog_case {
    int verbosity = 0;

    explicit clog_case(const std::string & name) {
        g_clog_path = g_clog_base + "." + name;
        g_clog_off  = 0;
        g_clog_files.push_back(g_clog_path);
        g_clog_prev_ok = true; // a read that did not find its marker in another case's file is not looked for in this one
        verbosity = common_log_get_verbosity_thold();
        common_log_set_verbosity_thold(LOG_LEVEL_DEBUG);
        common_log_set_stdo(common_log_main(), false);
        common_log_set_file(common_log_main(), g_clog_path.c_str());
    }

    ~clog_case() {
        common_log_set_file(common_log_main(), nullptr);
        common_log_set_stdo(common_log_main(), true);
        common_log_set_verbosity_thold(verbosity);
    }
};

// the slot and the token count of each line with "loaded cached prompt into slot N: T", in order (the rest of the line is not read;
// a line where the key is not followed by "N: T" is skipped); the kept state of verify-full reads them this way, the form-checked one is below
static std::vector<std::pair<int, int>> cache_loads(const std::vector<std::string> & lines) {
    static const char * key = "loaded cached prompt into slot ";
    std::vector<std::pair<int, int>> res;
    for (const auto & l : lines) {
        const size_t p = l.find(key);
        int slot = -1;
        int n    = -1;
        if (p != std::string::npos && sscanf(l.c_str() + p + strlen(key), "%d: %d tokens", &slot, &n) == 2) {
            res.emplace_back(slot, n);
        }
    }
    return res;
}

// the slot and the token count of the server's "<time> I srv  <func>: loaded cached prompt into slot N: T tokens, common prefix P, ..."
// lines, in order; false when a line with "loaded cached prompt into slot " does not have this form
static bool cache_loads(const std::vector<std::string> & lines, std::vector<std::pair<int, int>> & res) {
    static const std::regex re(R"(^\S+ I srv  \S+: loaded cached prompt into slot (\d{1,9}): (\d{1,9}) tokens, common prefix \d{1,9}, )");
    res.clear();
    for (const auto & l : lines) {
        if (l.find("loaded cached prompt into slot ") == std::string::npos) {
            continue;
        }
        std::smatch m;
        if (!std::regex_search(l, m, re)) {
            return false;
        }
        res.emplace_back(std::stoi(m[1].str()), std::stoi(m[2].str()));
    }
    return true;
}

static int count_lines(const std::vector<std::string> & lines, const std::string & key) {
    int n = 0;
    for (const auto & l : lines) {
        n += l.find(key) != std::string::npos;
    }
    return n;
}

// the lines of the server and the drafter that tell how a draft decode call without room ended
static const char * k_clog_cleared = "clearing slot ";                                         // saved to the prompt cache, then cleared
static const char * k_clog_purged  = "purging slot ";                                          // cleared without a save
static const char * k_clog_again   = "decoding the same rows again after room was freed";
static const char * k_clog_none    = "found no free space in the KV cache and no idle slot to clear";
static const char * k_clog_hook    = "LLAMA_TEST_DRAFT_FULL: the draft decode call at step";

// the draft samples of seq (debug lines of the MTP drafter: candidate, position, token, probability to 3 decimals), in order
static std::vector<std::string> draws_of(const std::vector<std::string> & lines, int seq) {
    const std::string key = string_format(" - seq_id %d, draft candidate ", seq);
    std::vector<std::string> res;
    for (const auto & l : lines) {
        const size_t p = l.find(key);
        const size_t e = p == std::string::npos ? p : l.find(')', p);
        if (e != std::string::npos) {
            res.push_back(l.substr(p, e + 1 - p));
        }
    }
    return res;
}

// the witness lines of the drafter with LLAMA_TEST_FLAG=1 for seq, per draft call in order: the count of samples and the proposal (as
// text), the hash of every candidate (token, probability bits) and the top probability of each sample
struct draw_wit {
    std::string        draws; // "draws N, proposal [...]"
    std::string        cand;
    std::vector<float> top;
};

static std::vector<draw_wit> draw_wits(const std::vector<std::string> & lines, int seq) {
    const std::string key = string_format("LLAMA_TEST_FLAG: seq %d: ", seq);
    std::vector<draw_wit> res;
    for (const auto & l : lines) {
        const size_t p  = l.find(key);
        const size_t pc = p == std::string::npos ? p : l.find(", candidates ", p);
        const size_t pt = pc == std::string::npos ? pc : l.find(", top [", pc);
        const size_t pe = pt == std::string::npos ? pt : l.find(']', pt);
        if (pe == std::string::npos) {
            continue;
        }
        draw_wit w;
        w.draws = l.substr(p + key.size(), pc - p - key.size());
        w.cand  = l.substr(pc + 13, pt - pc - 13);
        const std::string top = l.substr(pt + 7, pe - pt - 7);
        for (const auto & v : string_split<std::string>(top, ',')) {
            if (!v.empty()) {
                w.top.push_back(strtof(v.c_str(), nullptr));
            }
        }
        res.push_back(w);
    }
    return res;
}

// the hashes of the rows of the first attempt and of the attempt after room was freed, of every retry of a draft call (LLAMA_TEST_FLAG=1)
static std::vector<std::pair<std::string, std::string>> retry_rows(const std::vector<std::string> & lines) {
    static const char * key = "LLAMA_TEST_FLAG: rows of the first attempt ";
    std::vector<std::pair<std::string, std::string>> res;
    for (const auto & l : lines) {
        const size_t p = l.find(key);
        const size_t q = p == std::string::npos ? p : l.find(", of this one ", p);
        if (q != std::string::npos) {
            res.emplace_back(l.substr(p + strlen(key), q - p - strlen(key)), l.substr(q + 14, 16));
        }
    }
    return res;
}

// the input record after the first draft call that found no memory slot is a draft call of the same rows that did not fail
static bool decoded_again(const std::vector<ub_rec> & recs) {
    std::vector<const ub_rec *> in;
    for (const auto & r : recs) {
        if (r.input) {
            in.push_back(&r);
        }
    }
    for (size_t i = 0; i < in.size(); i++) {
        if (!in[i]->draft || !in[i]->failed) {
            continue;
        }
        if (i + 1 == in.size() || in[i]->rows.empty() || !in[i + 1]->draft || in[i + 1]->failed || in[i + 1]->rows.size() != in[i]->rows.size()) {
            return false;
        }
        for (size_t k = 0; k < in[i]->rows.size(); k++) {
            if (in[i]->rows[k].seq != in[i + 1]->rows[k].seq || in[i]->rows[k].pos != in[i + 1]->rows[k].pos) {
                return false;
            }
        }
        return true;
    }
    return false;
}

// the prompt rows (pos < n_prompt) of seq in the target or draft ubatches: (first position, rows) per ubatch
struct seq_view {
    std::vector<std::pair<llama_pos, int>> segs;
    bool alone    = true; // every ubatch with these rows holds only them
    int  first    = -1;   // index of the first and the last target ubatch with these rows
    int  last     = -1;
};

static seq_view view_of(const std::vector<ub_rec> & ubs, int seq, int n_prompt, bool draft) {
    seq_view v;
    for (size_t u = 0; u < ubs.size(); u++) {
        if (ubs[u].draft != draft) {
            continue;
        }
        int n = 0;
        llama_pos p0 = 0;
        for (const auto & r : ubs[u].rows) {
            if (r.seq == seq && r.pos < n_prompt) {
                p0 = n == 0 ? r.pos : std::min(p0, r.pos);
                n++;
            }
        }
        if (n == 0) {
            continue;
        }
        v.segs.push_back({ p0, n });
        v.alone = v.alone && n == (int) ubs[u].rows.size();
        v.first = v.first < 0 ? (int) u : v.first;
        v.last  = (int) u;
    }
    return v;
}

static std::string segs_str(const std::vector<std::pair<llama_pos, int>> & segs) {
    std::string res;
    for (const auto & [p0, n] : segs) {
        res += string_format(" %d+%d", p0, n);
    }
    return res;
}

// no target ubatch holds rows of a prompt and generated rows; n_prompt[seq] is the prompt length of each sequence
static bool one_role(const std::vector<ub_rec> & ubs, const std::vector<int> & n_prompt) {
    for (const auto & ub : ubs) {
        if (ub.draft) {
            continue;
        }
        bool has_p = false;
        bool has_g = false;
        for (const auto & r : ub.rows) {
            const bool p = r.seq >= 0 && r.seq < (int) n_prompt.size() && r.pos < n_prompt[r.seq];
            has_p |= p;
            has_g |= !p;
        }
        if (has_p && has_g) {
            return false;
        }
    }
    return true;
}

//
// the trace of the server (LOG_TRC lines of the decode calls and of the copies to the children) in a file while a server runs
//

// the path of a file of a case: next to LLAMA_TEST_SCHED_DUMP, else in the working directory
static std::string case_file(const std::string & name) {
    const char * dump = getenv("LLAMA_TEST_SCHED_DUMP");
    return string_format("%s.%s", dump ? dump : "test-server-sched", name.c_str());
}

struct server_trace {
    std::string path;
    int         verbosity = 0;

    // before the server loop starts: the log of this process goes to the file only, at trace level
    explicit server_trace(const std::string & name) {
        path = case_file("trace-" + name + ".log");
        verbosity = common_log_get_verbosity_thold();
        common_log_set_verbosity_thold(LOG_LEVEL_TRACE);
        common_log_set_stdo(common_log_main(), false);
        common_log_set_file(common_log_main(), path.c_str());
    }

    // after the loop thread is joined: the lines of the file; the log goes back to the console
    std::vector<std::string> finish() {
        common_log_set_file(common_log_main(), nullptr);
        common_log_set_stdo(common_log_main(), true);
        common_log_set_verbosity_thold(verbosity);

        std::vector<std::string> res;
        if (FILE * f = fopen(path.c_str(), "r")) {
            char buf[4096];
            while (fgets(buf, sizeof(buf), f)) {
                res.emplace_back(buf);
            }
            fclose(f);
        }
        return res;
    }
};

// a decode call of the trace: its outer batch (counted from 0, a batch starts with the call at off 0), off, rows, rows of the batch,
// the runs (" slot:n" + p for prompt rows, g for generated rows) and the index of its line
struct trace_call {
    int         batch = -1;
    int         off   = -1;
    int         n     = 0;
    int         n_all = 0;
    std::string runs;
    size_t      line  = 0;
};

static std::vector<trace_call> trace_calls(const std::vector<std::string> & lines) {
    std::vector<trace_call> res;
    int batch = -1;
    for (size_t i = 0; i < lines.size(); i++) {
        const size_t p = lines[i].find("decode call: off = ");
        if (p == std::string::npos) {
            continue;
        }
        trace_call c;
        char runs[1024] = { 0 };
        if (sscanf(lines[i].c_str() + p, "decode call: off = %d, n_tokens = %d of %d, runs:%1023[^\n]", &c.off, &c.n, &c.n_all, runs) < 3) {
            continue;
        }
        batch += c.off == 0 ? 1 : 0;
        c.batch = batch;
        c.runs  = runs;
        c.line  = i;
        res.push_back(c);
    }
    return res;
}

// the number of lines of the trace that hold key and come from the task id_task (the "task N |" of the slot log lines)
static int trace_task_lines(const std::vector<std::string> & lines, int id_task, const std::string & key) {
    const std::string tag = string_format("| task %d | ", id_task);
    int n = 0;
    for (const auto & l : lines) {
        n += l.find(tag) != std::string::npos && l.find(key) != std::string::npos ? 1 : 0;
    }
    return n;
}

// the lines of the trace with the copy of the state of a parent to its child slot
static std::vector<size_t> trace_copies(const std::vector<std::string> & lines, int id_child) {
    std::vector<size_t> res;
    const std::string key = string_format(" - copying state to child %d\n", id_child);
    for (size_t i = 0; i < lines.size(); i++) {
        if (lines[i].size() >= key.size() && lines[i].compare(lines[i].size() - key.size(), key.size(), key) == 0) {
            res.push_back(i);
        }
    }
    return res;
}

//
// the server
//

// LLAMA_TEST_SCHED_GPU: the mode of the mtp role of the servers of the running case, as tests/qwen4-gate-lines.h names it: "" an active
// role (it drafts), ":store-only" (it only mirrors: every request of the case has n_predict <= 2, so the server never drafts - the
// draft is capped at n_remaining - 1 = 0 - and the MTP context only stores the prompt rows, after the one graph of the load probe:
// gate_scope::probe)
static std::string g_gate_mtp_mode;

// LLAMA_TEST_SCHED_GPU: the gate lines of one server, from its creation to the end of its contexts. A member declared before the
// server context, so its destructor runs after the contexts printed their route lines. The roles: target active (every server of a
// GPU case gets at least one request, also the one that only reads the vocabulary), mtp as g_gate_mtp_mode - never a blanket allowance
// for a role without graphs.
struct gate_scope {
    size_t begin     = 0;
    bool   started   = false;
    bool   has_draft = false;
    bool   probe     = false; // the load decoded in the draft context (common_context_can_seq_rm): a store-only mtp is "store-only+probe"
    // the requests of the server (test_server::post() counts them, test_server::note_end() adds the end of each one that the case read):
    // a "store-only+probe" mtp needs every one of them with a final result that drafted nothing (check mtp.draft.none)
    qwen4_gate_requests reqs = { 0, {}, false };

    gate_scope() {
        std::lock_guard<std::mutex> lock(g_log_mutex);
        begin = g_gate.lines.size();
    }

    ~gate_scope() {
        if (!sched_gpu() || !started) {
            return;
        }
        std::vector<std::string> lines;
        {
            std::lock_guard<std::mutex> lock(g_log_mutex);
            lines.assign(g_gate.lines.begin() + (std::ptrdiff_t) std::min(begin, g_gate.lines.size()), g_gate.lines.end());
        }
        const char * off = getenv("GGML_KPERF_OFF");
        const bool   u25 = off != nullptr && strcmp(off, "qwen4.qsa_tok") == 0;
        std::vector<std::string> rs = { "target" };
        if (has_draft) {
            rs.push_back("mtp" + (probe && g_gate_mtp_mode == ":store-only" ? std::string(":store-only+probe") : g_gate_mtp_mode));
        }
        const auto res  = qwen4_gate_bind(lines, u25 ? QWEN4_GATE_ARM_OFF : QWEN4_GATE_ARM_ON, rs, false, {}, &reqs);
        const int  aggr = qwen4_gate_aggregate(res);
        for (const auto & r : res) {
            if (r.verdict != QWEN4_GATE_OK) {
                printf("gpu gate: %s %s: %s\n", r.name.c_str(), qwen4_gate_verdict_name(r.verdict), r.detail.c_str());
            }
        }
        std::string rnames;
        for (const auto & r : rs) {
            rnames += (rnames.empty() ? "" : ", ") + r;
        }
        const std::string what = string_format("gpu: the witness and route lines of the server's contexts (%s) bind the %s arm (%zu lines)",
                rnames.c_str(), u25 ? "off" : "on", lines.size());
        if (aggr == QWEN4_GATE_INVALID) {
            invalid(what);
        } else {
            check(aggr == QWEN4_GATE_OK, what);
        }
    }
};

struct test_server {
    gate_scope     gate;
    server_context ctx;
    std::thread    loop;

    const llama_vocab * vocab = nullptr;

    common_params params;

    std::vector<llama_logit_bias> logit_bias_eog;

    // before_loop: called on this thread before the loop thread starts (callbacks of the contexts, e.g. the abort callback); read the
    // contexts only after stop()
    bool start(const common_params & params_in, const std::function<void(server_context &)> & before_loop = nullptr) {
        params = params_in;

        // the CPU only, also in a GPU build: no device for the layers, the ops or the draft (LLAMA_TEST_SCHED_GPU: the command line's)
        if (!sched_gpu()) {
            params.devices                   = { nullptr };
            params.n_gpu_layers              = 0;
            params.no_op_offload             = true;
            params.speculative.draft.devices = { nullptr };
            params.speculative.draft.n_gpu_layers = 0;
        }
        // no fit, with LLAMA_TEST_SCHED_GPU too (the fixture gives -ngl): the fit creates a probe context of each role (target, MTP)
        // whose witness and route lines would reach the gate scope of this server next to the lines of its real contexts
        params.fit_params = false;

        if (!ctx.load_model(params)) {
            return false;
        }
        gate.started   = true;
        gate.has_draft = ctx.get_llama_context_dft() != nullptr;
        // the load of the server asks the draft context whether it removes a part of a sequence (common_context_can_seq_rm): without
        // recurrent snapshots (n_rs_seq 0, as every draft context: common_speculative_init_result) it decodes 2 tokens there, one
        // routed graph with an output, also in a server that never drafts
        gate.probe     = gate.has_draft && llama_n_rs_seq(ctx.get_llama_context_dft()) == 0;
        // a draft call drafts at least one token without a p-min exit (common/speculative.cpp: p_min 0 and no LLAMA_TEST_DRAFT_PMIN) and
        // without the drop of a draft below n-min (n_min 0): a request that drafted 0 tokens then had no draft call. The server reads
        // p_min and n_min of its start only (a request's speculative.p_min is not used by the drafter)
        gate.reqs.one_token = params.speculative.draft.p_min == 0.0f && params.speculative.draft.n_min == 0 &&
            getenv("LLAMA_TEST_DRAFT_PMIN") == nullptr;
        vocab          = llama_model_get_vocab(llama_get_model(ctx.get_llama_context()));
        logit_bias_eog = ctx.get_meta().logit_bias_eog;
        // LLAMA_TEST_SCHED_GPU: the abort callbacks of every server bind its decode calls to their context (bind_call(); on a device
        // the MTP mirror has no host states, so its records are draft only through them), also of a server of a reference or of the
        // vocabulary; a case with callbacks of its own sets them in before_loop. On the CPU only the cases that set them bind
        if (sched_gpu()) {
            set_abort_callbacks(ctx);
        }
        if (before_loop) {
            before_loop(ctx);
        }
        loop = std::thread([this]() {
            try {
                ctx.start_loop();
            } catch (const std::exception & e) {
                loop_threw = true;
                loop_err   = e.what();
            }
            loop_ended = true;
        });
        return true;
    }

    // the exception that ended the loop (read after stop())
    bool        loop_threw = false;
    std::string loop_err;
    std::atomic<bool> loop_ended{false};

    // the loop thread is joined, the contexts stay: their state can be read on this thread
    // a terminate() before the loop began is kept by the queue, so stop() right after start() ends the loop too
    void stop() {
        if (loop.joinable()) {
            ctx.terminate();
            loop.join();
        }
    }

    ~test_server() {
        stop();
    }

    struct result {
        bool        ok      = false;
        std::string err;
        int32_t     n_cache = -1;
        llama_tokens tokens;
        std::vector<completion_token_output> probs; // with n_probs, of the final result
        int64_t     n_draft = -1;                   // drafted tokens of the request (final result)
        int32_t     n_gen   = -1;                   // generated tokens of the request (final result)
        int         id_slot = -1;                   // the slot of the request (final result)
        server_slot_stats stats;
        bool        ended   = false;                // the error or the final result was read
    };

    // spans: the message spans of the prompt, default one user message; id_task: when not null, gets the id of the task
    std::unique_ptr<server_response_reader> post(int id_slot, const llama_tokens & prompt, const json & data,
            const std::vector<common_chat_msg_span> & spans = {}, int * id_task = nullptr) {
        server_task task(SERVER_TASK_TYPE_COMPLETION);

        std::unique_ptr<server_response_reader> rd(new server_response_reader(ctx.get_response_reader()));

        task.id      = rd->get_new_id();
        if (id_task) {
            *id_task = task.id;
        }
        task.id_slot = id_slot;
        task.tokens  = server_tokens(prompt, false);
        task.params  = server_schema::eval_llama_cmpl_schema(vocab, params, logit_bias_eog, data);
        task.cache_key = data.value("prompt_cache_key", std::string());
        if (spans.empty()) {
            task.params.message_spans.add(COMMON_CHAT_ROLE_USER, 0, prompt.size());
        } else {
            task.params.message_spans.spans = spans;
        }

        rd->post_task(std::move(task));
        gate.reqs.n_posted++;
        return rd;
    }

    // posts the requests in one push to the task queue: they start in the same step of the server, one reader per request
    std::vector<std::unique_ptr<server_response_reader>> post_together(const std::vector<std::tuple<int, llama_tokens, json>> & reqs) {
        std::vector<std::unique_ptr<server_response_reader>> rds;
        std::vector<server_task> tasks;
        for (const auto & [id_slot, prompt, data] : reqs) {
            server_task task(SERVER_TASK_TYPE_COMPLETION);

            rds.emplace_back(new server_response_reader(ctx.get_response_reader()));
            auto & rd = *rds.back();

            task.id      = rd.get_new_id();
            task.id_slot = id_slot;
            task.index   = 0;
            task.tokens  = server_tokens(prompt, false);
            task.params  = server_schema::eval_llama_cmpl_schema(vocab, params, logit_bias_eog, data);
            task.params.message_spans.add(COMMON_CHAT_ROLE_USER, 0, prompt.size());

            rd.id_tasks.insert(task.id);
            rd.states.push_back(task_result_state());
            rd.queue_results.add_waiting_task_id(task.id);

            // n_cmpl > 1: the child tasks, results with index 1 .. n_cmpl - 1
            for (int j = 1; j < task.params.n_cmpl; j++) {
                task.add_child(task.id, rd.get_new_id());
                auto & child = task.child_tasks.back();
                child.index = j;
                rd.id_tasks.insert(child.id);
                rd.states.push_back(task_result_state());
                rd.queue_results.add_waiting_task_id(child.id);
            }
            tasks.push_back(std::move(task));
        }
        rds.front()->queue_tasks.post(std::move(tasks));
        gate.reqs.n_posted += (int64_t) reqs.size();
        return rds;
    }

    // the results of each task of a reader as the server sent them, without the reader: next() stops at the first error and cancels the
    // other tasks of the reader, which would hide what the server did to them. Waits until every task has an error or a final result, or
    // for no new result for 2 s (a task that the server never ends).
    struct member {
        int         id_task  = -1;
        int         n_err    = 0;
        std::string err;
        int         n_tokens = 0; // of partial results
        int         n_final  = 0;
    };

    static std::vector<member> read_members(server_response_reader & rd, const std::vector<int> & ids) {
        std::vector<member> res(ids.size());
        for (size_t i = 0; i < ids.size(); i++) {
            res[i].id_task = ids[i];
        }
        auto n_open = [&]() {
            int n = 0;
            for (const auto & m : res) {
                n += m.n_err + m.n_final == 0 ? 1 : 0;
            }
            return n;
        };
        while (n_open() > 0) {
            auto out = rd.queue_results.recv_with_timeout(rd.id_tasks, 2);
            if (!out) {
                break;
            }
            for (auto & m : res) {
                if (m.id_task != out->id) {
                    continue;
                }
                if (out->is_error()) {
                    auto * e = dynamic_cast<server_task_result_error *>(out.get());
                    m.n_err++;
                    m.err = e ? e->err_msg : "error";
                } else if (auto * part = dynamic_cast<server_task_result_cmpl_partial *>(out.get())) {
                    m.n_tokens += (int) part->tokens.size();
                } else if (dynamic_cast<server_task_result_cmpl_final *>(out.get())) {
                    m.n_final++;
                }
            }
        }
        return res;
    }

    // the slots as SLOT_GET sees them on the thread of the server: (is_processing, id_task, n_decoded) per slot
    std::vector<std::tuple<bool, int, int>> get_slots() {
        std::vector<std::tuple<bool, int, int>> res;
        server_response_reader rd = ctx.get_response_reader();
        server_task task(SERVER_TASK_TYPE_SLOT_GET);
        task.id = rd.get_new_id();
        rd.post_task(std::move(task));
        auto out = rd.next([]() { return false; });
        auto * r = out ? dynamic_cast<server_task_result_slots *>(out.get()) : nullptr;
        for (const auto & sl : r ? r->slots_data : json::array()) {
            int n_decoded = 0;
            if (sl.contains("next_token") && !sl["next_token"].empty()) {
                n_decoded = sl["next_token"][0].value("n_decoded", 0);
            }
            res.emplace_back(sl.value("is_processing", false), sl.value("id_task", -1), n_decoded);
        }
        return res;
    }

    // SLOT_SAVE of a slot to path, on the thread of the server. While the slot processes a request the server defers it until the release
    // of the slot; a decode call of the same step can still clear the idle slot before it runs (--sched-invariant frees room that way).
    std::unique_ptr<server_response_reader> post_save(int id_slot, const std::string & path) {
        std::unique_ptr<server_response_reader> rd(new server_response_reader(ctx.get_response_reader()));
        server_task task(SERVER_TASK_TYPE_SLOT_SAVE);
        task.id                   = rd->get_new_id();
        task.id_slot              = id_slot;
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = path;
        task.slot_action.filepath = path;
        rd->post_task(std::move(task));
        return rd;
    }

    // the result of a SLOT_SAVE: false on an error
    static bool wait_save(server_response_reader & rd) {
        auto out = rd.next([]() { return false; });
        return out && !out->is_error();
    }

    bool save_slot(int id_slot, const std::string & path) {
        return wait_save(*post_save(id_slot, path));
    }

    // SLOT_RESTORE of a slot from path: the number of tokens that the server restored, -1 on an error (err)
    int restore_slot(int id_slot, const std::string & path, std::string & err) {
        server_response_reader rd = ctx.get_response_reader();
        server_task task(SERVER_TASK_TYPE_SLOT_RESTORE);
        task.id                   = rd.get_new_id();
        task.id_slot              = id_slot;
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = path;
        task.slot_action.filepath = path;
        rd.post_task(std::move(task));
        auto out = rd.next([]() { return false; });
        if (!out || out->is_error()) {
            auto * e = out ? dynamic_cast<server_task_result_error *>(out.get()) : nullptr;
            err = e ? e->err_msg : "no result";
            return -1;
        }
        auto * r = dynamic_cast<server_task_result_slot_save_load *>(out.get());
        return r ? (int) r->n_tokens : -1;
    }

    // SLOT_ERASE of a slot: false on an error
    bool erase_slot(int id_slot) {
        server_response_reader rd = ctx.get_response_reader();
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id                  = rd.get_new_id();
        task.id_slot             = id_slot;
        task.slot_action.id_slot = id_slot;
        rd.post_task(std::move(task));
        auto out = rd.next([]() { return false; });
        return out && !out->is_error();
    }

    // adds the next result of the reader to res (the tokens of a partial result, or the end: an error or the final result, "no result"
    // when should_stop() is true first)
    static void add_next(server_response_reader & rd, result & res, const std::function<bool()> & should_stop = []() { return false; }) {
        auto out = rd.next(should_stop);
        if (!out) {
            res.err   = "no result";
            res.ended = true;
            return;
        }
        if (out->is_error()) {
            auto * e = dynamic_cast<server_task_result_error *>(out.get());
            res.err   = e ? e->err_msg : "error";
            res.ended = true;
            return;
        }
        if (auto * part = dynamic_cast<server_task_result_cmpl_partial *>(out.get())) {
            res.tokens.insert(res.tokens.end(), part->tokens.begin(), part->tokens.end());
            return;
        }
        if (auto * fin = dynamic_cast<server_task_result_cmpl_final *>(out.get())) {
            res.ok      = true;
            res.n_cache = fin->n_prompt_tokens_cache;
            res.n_gen   = fin->n_decoded;
            res.id_slot = fin->id_slot;
            // in stream mode the tokens came in the partial results, the final one has none
            res.tokens.insert(res.tokens.end(), fin->tokens.begin(), fin->tokens.end());
            res.probs   = fin->probs_output;
            res.n_draft = (int64_t) fin->stats.n_draft_tokens;
            res.stats   = fin->stats;
            res.ended   = true;
        }
    }

    // waits for n generated tokens of a streamed request (the first partial result, sent when the prompt starts, has none); false when
    // the request ended before: its end is in res, wait(rd, res) returns it
    static bool first_token(server_response_reader & rd, result & res, int n = 1) {
        while ((int) res.tokens.size() < n && !res.ended) {
            add_next(rd, res);
        }
        return (int) res.tokens.size() >= n;
    }

    // a streamed request: each token with the n_decoded of its partial result and the bits of its probabilities
    struct tok_rec {
        int32_t     n_decoded = 0;
        llama_token tok       = LLAMA_TOKEN_NULL;
        uint32_t    prob      = 0;
        std::vector<std::pair<llama_token, uint32_t>> probs;

        bool operator==(const tok_rec & o) const {
            return n_decoded == o.n_decoded && tok == o.tok && prob == o.prob && probs == o.probs;
        }
    };

    struct stream_result {
        bool                 ok = false;
        std::string          err;
        std::vector<tok_rec> toks;
        int32_t              n_cache = -1; // of the final result
        stop_type            stop    = STOP_TYPE_NONE;
        std::string          stopping_word;
        int64_t              n_draft = -1; // drafted tokens of the final result (-1: no final result read)
    };

    static uint32_t bits(float v) {
        uint32_t u;
        memcpy(&u, &v, sizeof(u));
        return u;
    }

    // reads the results of a streamed request into res until it has n tokens, or to its end with n < 0; false on an error
    static bool read_stream(server_response_reader & rd, stream_result & res, int n = -1) {
        while (n < 0 || (int) res.toks.size() < n) {
            auto out = rd.next([]() { return false; });
            if (!out) {
                res.err = "no result";
                return false;
            }
            if (out->is_error()) {
                auto * e = dynamic_cast<server_task_result_error *>(out.get());
                res.err = e ? e->err_msg : "error";
                return false;
            }
            if (auto * part = dynamic_cast<server_task_result_cmpl_partial *>(out.get())) {
                for (const llama_token t : part->tokens) {
                    tok_rec r;
                    r.n_decoded = part->n_decoded;
                    r.tok       = t;
                    r.prob      = bits(part->prob_output.prob);
                    for (const auto & p : part->prob_output.probs) {
                        r.probs.push_back({ p.tok, bits(p.prob) });
                    }
                    res.toks.push_back(std::move(r));
                }
                continue;
            }
            if (auto * fin = dynamic_cast<server_task_result_cmpl_final *>(out.get())) {
                res.ok            = true;
                res.n_cache       = fin->n_prompt_tokens_cache;
                res.stop          = fin->stop;
                res.stopping_word = fin->stopping_word;
                res.n_draft       = (int64_t) fin->stats.n_draft_tokens;
                dump_stream(res);
                return n < 0;
            }
        }
        return true;
    }

    // LLAMA_TEST_SCHED_DUMP=FILE: the tokens of a completed streamed request (n_decoded, token, probability bits)
    static void dump_stream(const stream_result & res) {
        const char * path = getenv("LLAMA_TEST_SCHED_DUMP");
        FILE * f = path ? fopen(path, "a") : nullptr;
        if (!f) {
            return;
        }
        fprintf(f, "result:");
        for (const auto & t : res.toks) {
            fprintf(f, " %d:%d:%08x", t.n_decoded, t.tok, t.prob);
            for (const auto & [tok, prob] : t.probs) {
                fprintf(f, ",%d:%08x", tok, prob);
            }
        }
        fprintf(f, "\n");
        fclose(f);
    }

    // the streamed results of all tasks of a reader by index, to the end of all of them; false on an error (it stops the others)
    static bool read_streams(server_response_reader & rd, std::vector<stream_result> & res) {
        size_t n_done = 0;
        while (n_done < res.size()) {
            auto out = rd.next([]() { return false; });
            if (!out) {
                for (auto & r : res) {
                    r.err = r.ok ? r.err : "no result";
                }
                return false;
            }
            if (out->is_error()) {
                auto * e = dynamic_cast<server_task_result_error *>(out.get());
                for (auto & r : res) {
                    r.err = r.ok ? r.err : (e ? e->err_msg : "error");
                }
                return false;
            }
            if (out->index >= res.size()) {
                continue;
            }
            auto & r = res[out->index];
            if (auto * part = dynamic_cast<server_task_result_cmpl_partial *>(out.get())) {
                for (const llama_token t : part->tokens) {
                    tok_rec tr;
                    tr.n_decoded = part->n_decoded;
                    tr.tok       = t;
                    tr.prob      = bits(part->prob_output.prob);
                    for (const auto & pr : part->prob_output.probs) {
                        tr.probs.push_back({ pr.tok, bits(pr.prob) });
                    }
                    r.toks.push_back(std::move(tr));
                }
                continue;
            }
            if (auto * fin = dynamic_cast<server_task_result_cmpl_final *>(out.get())) {
                r.ok      = true;
                r.n_cache = fin->n_prompt_tokens_cache;
                r.n_draft = (int64_t) fin->stats.n_draft_tokens;
                n_done++;
            }
        }
        return true;
    }

    // reads the partial results of a streamed request until it has n generated tokens, which it appends to tokens
    static bool read_tokens(server_response_reader & rd, int n, llama_tokens & tokens) {
        int n_tokens = 0;
        while (n_tokens < n) {
            auto out = rd.next([]() { return false; });
            auto * part = out ? dynamic_cast<server_task_result_cmpl_partial *>(out.get()) : nullptr;
            if (!out || out->is_error() || part == nullptr) {
                return false;
            }
            tokens.insert(tokens.end(), part->tokens.begin(), part->tokens.end());
            n_tokens += (int) part->tokens.size();
        }
        return true;
    }

    // the end of a request, or "no result" once the loop ended without it (one polling interval later) or after timeout_s
    result wait_loop(server_response_reader & rd, int timeout_s) {
        const auto t_end = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
        result res;
        while (!res.ended) {
            add_next(rd, res, [&]() { return loop_ended || std::chrono::steady_clock::now() >= t_end; });
        }
        return res;
    }

    // tokens: of the final result, or of the partial results of a streamed request that failed; from: what first_token() read;
    // timeout_s >= 0: "no result" when no end came in that time (0 after stop(): what the server sent before it stopped)
    static result wait(server_response_reader & rd, result from, int timeout_s = -1) {
        const auto t_end = std::chrono::steady_clock::now() + std::chrono::seconds(std::max(timeout_s, 0));
        const auto stop  = [&]() { return timeout_s >= 0 && std::chrono::steady_clock::now() >= t_end; };
        while (!from.ended) {
            add_next(rd, from, stop);
        }
        return from;
    }

    static result wait(server_response_reader & rd) {
        return wait(rd, result());
    }

    // LLAMA_TEST_SCHED_GPU: the end of a request of this server as the case read it, for the gate of a "store-only+probe" mtp role (a
    // case with such a role brings every request it posted here once): the drafted tokens of its successful final result, else -1 (an
    // error or no result: no n_draft, never read as 0)
    void note_end(const result & r) {
        gate.reqs.n_draft.push_back(r.ok ? r.n_draft : -1);
    }

    void note_end(const stream_result & r) {
        gate.reqs.n_draft.push_back(r.ok ? r.n_draft : -1);
    }
};

// a slot file of SLOT_SAVE (tools/server/server-context.cpp): the tokens of the slot, the llama state payload of the target, the context
// checkpoints (SCKP) and the draft state (SDFT: the draft context and the speculative state)
struct slot_file {
    bool        ok = false;
    std::string err;

    std::vector<llama_token> tokens;
    std::vector<uint8_t>     tgt;

    struct ckpt {
        int64_t   n_tokens = 0;
        llama_pos pos_min  = 0;
        llama_pos pos_max  = 0;
        std::vector<uint8_t> tgt;
        std::vector<uint8_t> dft;
        std::vector<uint8_t> spec;
    };
    std::vector<ckpt> ckpts;

    bool                 has_draft = false;
    std::vector<uint8_t> dft;
    std::vector<uint8_t> spec;

    std::vector<int64_t> ckpt_n_tokens() const {
        std::vector<int64_t> res;
        for (const auto & c : ckpts) {
            res.push_back(c.n_tokens);
        }
        return res;
    }
};

struct byte_reader {
    const std::vector<uint8_t> & data;
    size_t p;
    size_t end;

    template <typename T> bool get(T & v) {
        if (end - p < sizeof(T)) {
            return false;
        }
        memcpy(&v, data.data() + p, sizeof(T));
        p += sizeof(T);
        return true;
    }

    bool get_buf(std::vector<uint8_t> & buf) {
        uint64_t n = 0;
        if (!get(n) || n > end - p) {
            return false;
        }
        buf.assign(data.begin() + p, data.begin() + p + n);
        p += n;
        return true;
    }
};

static const uint32_t slot_ckpt_magic  = 0x504b4353; // "SCKP"
static const uint32_t slot_draft_magic = 0x54464453; // "SDFT"

static slot_file read_slot_file(const std::string & path) {
    slot_file res;
    std::vector<uint8_t> data;
    if (FILE * f = fopen(path.c_str(), "rb")) {
        uint8_t buf[65536];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), f)) > 0) {
            data.insert(data.end(), buf, buf + n);
        }
        fclose(f);
    } else {
        res.err = "cannot open " + path;
        return res;
    }

    byte_reader r = { data, 0, data.size() };
    uint32_t magic = 0, version = 0, n_tok = 0;
    if (!r.get(magic) || magic != LLAMA_STATE_SEQ_MAGIC || !r.get(version) || !r.get(n_tok) || (size_t) n_tok * sizeof(llama_token) > r.end - r.p) {
        res.err = "bad header";
        return res;
    }
    // the token list of server_tokens::serialize(): LLAMA_TOKEN_NULL, a version, the tokens (count, ids), the media keys (count, ...);
    // else a plain list
    std::vector<llama_token> packed(n_tok);
    memcpy(packed.data(), data.data() + r.p, n_tok * sizeof(llama_token));
    r.p += n_tok * sizeof(llama_token);
    if (!packed.empty() && packed[0] == LLAMA_TOKEN_NULL) {
        const size_t n = packed.size() >= 3 ? (uint32_t) packed[2] : 0;
        if (packed.size() < 3 || n + 3 > packed.size()) {
            res.err = "bad token list";
            return res;
        }
        res.tokens.assign(packed.begin() + 3, packed.begin() + 3 + n);
    } else {
        res.tokens = packed;
    }
    const size_t p0 = r.p;

    // the sections are found from the end: the draft state ends the file, the checkpoints end where it starts; a candidate start must
    // read to that end exactly
    auto parse_draft = [&](size_t t, slot_file & out) {
        byte_reader q = { data, t, data.size() };
        uint32_t m = 0, v = 0;
        return q.get(m) && m == slot_draft_magic && q.get(v) && v == 1 && q.get_buf(out.dft) && q.get_buf(out.spec) && q.p == q.end;
    };
    auto parse_ckpts = [&](size_t t, size_t end, slot_file & out) {
        byte_reader q = { data, t, end };
        uint32_t m = 0, v = 0, count = 0;
        if (!q.get(m) || m != slot_ckpt_magic || !q.get(v) || v != 1 || !q.get(count)) {
            return false;
        }
        out.ckpts.clear();
        for (uint32_t i = 0; i < count; i++) {
            slot_file::ckpt c;
            if (!q.get(c.n_tokens) || !q.get(c.pos_min) || !q.get(c.pos_max) || !q.get_buf(c.tgt) || !q.get_buf(c.dft) || !q.get_buf(c.spec)) {
                return false;
            }
            out.ckpts.push_back(std::move(c));
        }
        return q.p == q.end;
    };

    // a candidate is read into a copy, only a section that reads to its end is kept
    size_t t_draft = data.size();
    for (size_t t = p0; t + 8 <= data.size(); t++) {
        uint32_t m;
        memcpy(&m, data.data() + t, sizeof(m));
        slot_file cur;
        if (m == slot_draft_magic && parse_draft(t, cur)) {
            t_draft       = t;
            res.has_draft = true;
            res.dft       = std::move(cur.dft);
            res.spec      = std::move(cur.spec);
            break;
        }
    }
    size_t t_ckpt = t_draft;
    for (size_t t = p0; t + 12 <= t_draft; t++) {
        uint32_t m;
        memcpy(&m, data.data() + t, sizeof(m));
        slot_file cur;
        if (m == slot_ckpt_magic && parse_ckpts(t, t_draft, cur)) {
            t_ckpt    = t;
            res.ckpts = std::move(cur.ckpts);
            break;
        }
    }
    res.tgt.assign(data.begin() + p0, data.begin() + t_ckpt);
    res.ok = true;
    return res;
}

static common_params base_params(const common_params & params_in) {
    common_params params = params_in;
    params.n_parallel               = 2;
    params.kv_unified               = true;
    params.n_ctx                    = 256; // the KV cache size is a multiple of 256
    params.n_batch                  = 32;
    params.n_ubatch                 = 16;
    params.n_ctx_checkpoints        = 8;
    params.cache_ram_mib            = 0;
    params.ctx_exceed_fail_one      = true;
    params.speculative.types        = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    params.speculative.draft.n_max  = 3;
    params.speculative.draft.n_min  = 0;
    params.speculative.draft.p_min  = 0.0f;
    return params;
}

// the rows of seq in a record: (first position, count), and whether the record holds other rows
static std::pair<llama_pos, int> rows_of(const ub_rec & rec, int seq, bool * other = nullptr) {
    llama_pos p0 = -1;
    int n = 0;
    for (const auto & r : rec.rows) {
        if (r.seq == seq) {
            p0 = n == 0 ? r.pos : std::min(p0, r.pos);
            n++;
        } else if (other) {
            *other = true;
        }
    }
    return { p0, n };
}

// the index of the next input record of a target call after i, or recs.size()
static size_t next_target_call(const std::vector<ub_rec> & recs, size_t i) {
    for (size_t j = i + 1; j < recs.size(); j++) {
        if (recs[j].input && !recs[j].draft) {
            return j;
        }
    }
    return recs.size();
}

// the first token where two streamed results differ, -1 if equal
static int first_diff(const test_server::stream_result & a, const test_server::stream_result & b) {
    const size_t n = std::min(a.toks.size(), b.toks.size());
    for (size_t i = 0; i < n; i++) {
        if (!(a.toks[i] == b.toks[i])) {
            return (int) i;
        }
    }
    return a.toks.size() == b.toks.size() ? -1 : (int) n;
}

// CPU attention reduces in physical KV order. Check choices across layouts and probability bits against a matching layout.
static bool same_choices(const test_server::stream_result & a, const test_server::stream_result & b) {
    if (!a.ok || !b.ok || a.toks.size() != b.toks.size()) {
        return false;
    }
    for (size_t i = 0; i < a.toks.size(); ++i) {
        const auto & x = a.toks[i];
        const auto & y = b.toks[i];
        if (x.n_decoded != y.n_decoded || x.tok != y.tok || x.probs.empty() || x.probs.size() != y.probs.size()) {
            return false;
        }
        for (size_t j = 0; j < x.probs.size(); ++j) {
            if (x.probs[j].first != y.probs[j].first) {
                return false;
            }
        }
    }
    return true;
}

// the tokens of a streamed result carry n_decoded 1, 2, 3, ...: no token is sent twice or skipped
static bool seq_numbers_ok(const test_server::stream_result & r) {
    for (size_t i = 0; i < r.toks.size(); i++) {
        if (r.toks[i].n_decoded != (int32_t) i + 1) {
            return false;
        }
    }
    return !r.toks.empty();
}

static const json data_prompt = { { "n_predict", 2 }, { "temperature", 0.0 }, { "cache_prompt", false } };

// Scale 2048:256 to the 32-token batch of the CPU fixture.
static common_params ladder_params(const common_params & params_in) {
    common_params p = base_params(params_in);
    p.checkpoint_stride       = 32;
    p.checkpoint_tail_stride  = 4;
    p.checkpoint_tail_halving = true;
    return p;
}

// chunks: B alone, next to a generating A, next to a prompt of A
static void run_chunks(const common_params & params) {
    test_server srv;
    if (!srv.start(params)) {
        check(false, "chunks: the server context loads the model");
        return;
    }
    const int n_vocab = llama_vocab_n_tokens(srv.vocab);

    const llama_tokens pb = make_tokens(70, 1, n_vocab);
    const llama_tokens pa = make_tokens(90, 2, n_vocab);
    const int nb = (int) pb.size();
    const int na = (int) pa.size();

    // B alone
    take_ubatches();
    {
        auto rd = srv.post(1, pb, data_prompt);
        check(test_server::wait(*rd).ok, "chunks: B alone");
    }
    const auto ub_alone = take_ubatches("chunks: B alone");
    const auto ref     = view_of(ub_alone, 1, nb, false);
    const auto ref_dft = view_of(ub_alone, 1, nb, true);
    printf("chunks: B alone: target%s, draft%s\n", segs_str(ref.segs).c_str(), segs_str(ref_dft.segs).c_str());
    check(!ref.segs.empty() && !ref_dft.segs.empty(), "chunks: the debug lines give the ubatches of B in the target and in the draft");

    auto compare = [&](const char * name, const std::vector<ub_rec> & ubs, const std::vector<int> & n_prompt) {
        const auto v     = view_of(ubs, 1, nb, false);
        const auto v_dft = view_of(ubs, 1, nb, true);
        printf("chunks: B %s: target%s, draft%s\n", name, segs_str(v.segs).c_str(), segs_str(v_dft.segs).c_str());
        check(v.segs == ref.segs, string_format("chunks: B %s: the target ubatches of its prompt have the boundaries of B alone", name));
        check(v_dft.segs == ref_dft.segs, string_format("chunks: B %s: the draft ubatches of its prompt have the boundaries of B alone", name));
        check(v.alone && v_dft.alone, string_format("chunks: B %s: the ubatches of its prompt hold no other rows", name));
        check(one_role(ubs, n_prompt), string_format("chunks: B %s: no target ubatch holds prompt and generated rows", name));
        return v;
    };

    // next to a generating A
    {
        json data_gen = { { "n_predict", 64 }, { "temperature", 0.0 }, { "cache_prompt", false }, { "ignore_eos", true }, { "stream", true } };
        auto rda = srv.post(0, make_tokens(20, 3, n_vocab), data_gen);
        test_server::result ea;
        check(test_server::first_token(*rda, ea), "chunks: A generates");
        take_ubatches();

        auto rdb = srv.post(1, pb, data_prompt);
        check(test_server::wait(*rdb).ok, "chunks: B next to a generating A");
        const auto ubs = take_ubatches("chunks: B next to a generating A");
        check(test_server::wait(*rda, ea).ok, "chunks: A ends");

        const auto v = compare("next to a generating A", ubs, { 20, nb });

        // A generated between the first and the last ubatch of B
        bool overlap = false;
        for (int u = v.first; u >= 0 && u <= v.last; u++) {
            for (const auto & r : ubs[u].rows) {
                overlap |= !ubs[u].draft && r.seq == 0;
            }
        }
        check(overlap, "chunks: A generated while B processed its prompt");

        // the generated tokens of A do not take the prompt budget: the first two pieces of B (n_batch = 2 pieces) are decoded in one
        // step, no generated ubatch of A between them
        std::vector<int> ub_b;
        for (int u = 0; u < (int) ubs.size(); u++) {
            bool has_b = false;
            for (const auto & r : ubs[u].rows) {
                has_b |= !ubs[u].draft && r.seq == 1 && r.pos < nb;
            }
            if (has_b) {
                ub_b.push_back(u);
            }
        }
        bool a_between = ub_b.size() < 2;
        for (int u = ub_b.size() < 2 ? 0 : ub_b[0] + 1; u >= 0 && ub_b.size() >= 2 && u < ub_b[1]; u++) {
            for (const auto & r : ubs[u].rows) {
                a_between |= !ubs[u].draft && r.seq == 0;
            }
        }
        check(!a_between, "chunks: the first two pieces of B are decoded in one step next to the generated tokens of A");
    }

    // next to a prompt of A
    {
        auto rda = srv.post(0, pa, data_prompt);
        auto rdb = srv.post(1, pb, data_prompt);
        check(test_server::wait(*rda).ok, "chunks: A next to B");
        check(test_server::wait(*rdb).ok, "chunks: B next to a prompt of A");
        const auto ubs = take_ubatches("chunks: B next to a prompt of A");

        const auto v = compare("next to a prompt of A", ubs, { na, nb });

        const auto va = view_of(ubs, 0, na, false);
        check(va.last > v.first && v.last > va.first, "chunks: the prompts of A and B were processed at the same time");
    }

    if (params.checkpoint_tail_halving) {
        auto saved = [&](int slot, const std::vector<int64_t> & positions) {
            const auto path = case_file(string_format("chunks-ladder-%d.slot", slot));
            const auto sf = srv.save_slot(slot, path) ? read_slot_file(path) : slot_file();
            return sf.ok && sf.ckpt_n_tokens() == positions;
        };
        check(saved(0, { 32, 64, 80, 88 }), "chunks: A saves its own steps");
        check(saved(1, { 32, 64, 68 }), "chunks: B does not save at a shared batch limit");
    }
    srv.stop();
}

// verify: drafts of unequal length in the same steps
static void run_verify(const common_params & params_in) {
    test_server srv;
    if (!srv.start(base_params(params_in))) {
        check(false, "verify: the server context loads the model");
        return;
    }
    const int n_vocab = llama_vocab_n_tokens(srv.vocab);

    const json data_a = { { "n_predict", 9 },  { "temperature", 0.0 }, { "cache_prompt", false }, { "ignore_eos", true } };
    const json data_b = { { "n_predict", 40 }, { "temperature", 0.0 }, { "cache_prompt", false }, { "ignore_eos", true } };

    take_ubatches();
    auto rda = srv.post(0, make_tokens(24, 4, n_vocab), data_a);
    auto rdb = srv.post(1, make_tokens(24, 5, n_vocab), data_b);
    const auto ra = test_server::wait(*rda);
    const auto rb = test_server::wait(*rdb);
    check(ra.ok, "verify: A (n_predict 9) ends without an error" + (ra.ok ? std::string() : ": " + ra.err));
    check(rb.ok, "verify: B (n_predict 40) ends without an error" + (rb.ok ? std::string() : ": " + rb.err));

    // a target ubatch with generated rows of both slots of unequal count: the drafts of A were shorter in a step of both
    const auto ubs = take_ubatches("verify");
    bool unequal = false;
    for (size_t u = 0; u + 1 < ubs.size(); u++) {
        int na = 0;
        int nb = 0;
        for (size_t w = u; w < std::min(ubs.size(), u + 2); w++) {
            if (ubs[w].draft) {
                continue;
            }
            for (const auto & r : ubs[w].rows) {
                na += r.seq == 0 && r.pos >= 24;
                nb += r.seq == 1 && r.pos >= 24;
            }
        }
        unequal |= na > 0 && nb > 0 && na != nb && na + nb <= 8;
    }
    check(unequal, "verify: a step held generated runs of unequal length of both slots");

    srv.stop();
}

// kvfull: the abort callback of the target context holds the thread of the server (it never aborts) in the call that decodes a row of A
// (seq 0) at g_hold_pos or later, until the test releases it: B is posted while A is held and starts in the next step (by construction,
// not by timing). The hold records how it ended: the test sets g_hold_b_posted with the release once the post of B returned
static std::mutex              g_hold_mutex;
static std::condition_variable g_hold_cv;
static std::atomic<bool>       g_hold_armed(false);
static llama_context *         g_hold_ctx      = nullptr;
static llama_pos               g_hold_pos      = 0;
static bool                    g_hold_released = false;
static bool                    g_hold_b_posted = false;
static llama_pos               g_hold_a_at     = -1; // the last position of A in the memory when it held; -1: not held
static std::string             g_hold_end;           // how the hold ended (empty: not held)

static const char * k_hold_ok = "released after the post of B";

static bool hold_a(void * /*data*/) {
    if (!g_hold_armed) {
        return false;
    }
    std::unique_lock<std::mutex> lock(g_hold_mutex);
    const llama_pos p = llama_memory_seq_pos_max(llama_get_memory(g_hold_ctx), 0);
    if (!g_hold_armed || p < g_hold_pos) {
        return false;
    }
    g_hold_armed = false;
    g_hold_a_at  = p;
    g_hold_cv.notify_all();
    // the test releases it once B is posted, at most 60 s: A goes on after an expired hold, the attempt is INVALID
    const bool released = g_hold_cv.wait_for(lock, std::chrono::seconds(60), [] { return g_hold_released; });
    g_hold_end = !released ? "expired before the release" : g_hold_b_posted ? k_hold_ok : "released before the post of B";
    return false;
}

// kvfull: A generates, the prompt of B does not fit next to it (the KV cache has 256 cells, n_ctx is a multiple of 256)
static void run_kvfull(const common_params & params_in) {
    common_params params = base_params(params_in);

    // the prompt of B alone, in a server of its own
    seq_view ref_b;
    {
        test_server srv;
        if (!srv.start(params)) {
            check(false, "kvfull: the server context loads the model");
            return;
        }
        take_ubatches();
        auto rd = srv.post(1, make_tokens(130, 7, llama_vocab_n_tokens(srv.vocab)), data_prompt);
        check(test_server::wait(*rd).ok, "kvfull: B alone");
        ref_b = view_of(take_ubatches("kvfull: B alone"), 1, 130, false);
        srv.stop();
    }

    // the positions of A's row that holds A, in order, until the first call without room is a draft call: 100 to 248 in steps of 4
    // (LLAMA_TEST_SCHED_KVFULL_HOLD=<pos>: that position only)
    std::vector<llama_pos> positions;
    for (llama_pos p = 100; p <= 248; p += 4) {
        positions.push_back(p);
    }
    if (const char * v = getenv("LLAMA_TEST_SCHED_KVFULL_HOLD")) {
        char * end = nullptr;
        const long x = strtol(v, &end, 10);
        if (*v == '\0' || *end != '\0' || x < 100 || x > 248) {
            check(false, string_format("kvfull: LLAMA_TEST_SCHED_KVFULL_HOLD=%s is a position of A's generated rows (100 to 248)", v));
            return;
        }
        positions = { (llama_pos) x };
    }
    printf("kvfull: hold positions %d to %d (%zu)\n", positions.front(), positions.back(), positions.size());

    auto expected_err = [](const test_server::result & r) {
        return r.ok || r.err == "failed to draft" || r.err == "Context size has been exceeded.";
    };

    int n_inel = 0, n_inv = 0;
    std::string inv_attempts; // the attempts without a valid hold
    for (size_t ip = 0; ip < positions.size(); ip++) {
        const int       attempt  = (int) ip + 1;
        const llama_pos hold_pos = positions[ip];
        {
            std::lock_guard<std::mutex> lock(g_hold_mutex);
            g_hold_pos      = hold_pos;
            g_hold_released = false;
            g_hold_b_posted = false;
            g_hold_a_at     = -1;
            g_hold_end.clear();
        }
        test_server srv;
        if (!srv.start(params, [](server_context & ctx) {
                g_hold_ctx = ctx.get_llama_context();
                llama_set_abort_callback(g_hold_ctx, hold_a, nullptr);
            })) {
            check(false, "kvfull: the server context loads the model");
            return;
        }
        const int n_vocab = llama_vocab_n_tokens(srv.vocab);

        take_ubatches();
        std::vector<std::string> lines;
        bool log_ok = take_common_log(lines);
        g_hold_armed = true;
        const json data_gen = { { "n_predict", 150 }, { "temperature", 0.0 }, { "cache_prompt", false }, { "ignore_eos", true }, { "stream", true } };
        auto rda = srv.post(0, make_tokens(100, 6, n_vocab), data_gen);
        bool held = false;
        {
            std::unique_lock<std::mutex> lock(g_hold_mutex);
            held = g_hold_cv.wait_for(lock, std::chrono::seconds(300), [] { return g_hold_a_at >= 0; });
            g_hold_armed = false;
        }
        std::unique_ptr<server_response_reader> rdb;
        if (held) {
            rdb = srv.post(1, make_tokens(130, 7, n_vocab), data_prompt);
        }
        {
            std::lock_guard<std::mutex> lock(g_hold_mutex);
            g_hold_b_posted = rdb != nullptr;
            g_hold_released = true;
            g_hold_cv.notify_all();
        }
        const auto ra = test_server::wait(*rda);
        test_server::result rb;
        if (rdb) {
            rb = test_server::wait(*rdb);
        }
        std::vector<ub_rec> calls;
        const auto ubs = take_ubatches("kvfull: together", false, &calls);
        const auto fc  = failed_calls(calls);
        log_ok = take_common_log(lines) && log_ok;
        const int n_cleared = count_lines(lines, k_clog_cleared) + count_lines(lines, k_clog_purged);
        const int n_again   = count_lines(lines, k_clog_again);
        const int n_none    = count_lines(lines, k_clog_none);
        srv.stop();
        g_hold_ctx = nullptr;

        // B was posted while A was held only when the hold ended with its release after the post of B
        std::string hold_end;
        {
            std::lock_guard<std::mutex> lock(g_hold_mutex);
            hold_end = held ? g_hold_end : "";
        }
        const bool hold_ok  = held && hold_end == k_hold_ok;
        const bool eligible = hold_ok && !fc.empty() && fc[0].rfind("draft", 0) == 0;
        const std::string rec = !held ? "INVALID (A did not reach the hold)" : !hold_ok ? "INVALID (the hold " + hold_end + ")" : eligible ? "JUDGED" :
                                "INELIGIBLE (the first call without room is " + (fc.empty() ? std::string("none") : fc[0]) + ", not a draft call)";
        printf("kvfull: attempt %d: %s; A held at position %d, the hold %s; A %s, B %s; the calls that found no room: %s; slots cleared %d, "
                "decoded again %d, no idle slot %d%s\n", attempt, rec.c_str(), g_hold_a_at, held ? hold_end.c_str() : "not reached",
                ra.ok ? "ok" : ra.err.c_str(), !rdb ? "not sent" : rb.ok ? "ok" : rb.err.c_str(), join(fc).c_str(), n_cleared, n_again, n_none,
                log_ok ? "" : " (the log was not read up to its marker)");

        // in every attempt: no unexpected error, the prompt ubatches of B (when it was sent) are whole pieces of B alone, in order
        check(expected_err(ra) && (!rdb || expected_err(rb)),
                "kvfull: in every attempt A and B end without an error other than \"failed to draft\" or \"Context size has been exceeded.\"");
        if (rdb) {
            const auto v = view_of(ubs, 1, 130, false);
            printf("kvfull: B: alone%s, together%s\n", segs_str(ref_b.segs).c_str(), segs_str(v.segs).c_str());
            const bool prefix = !v.segs.empty() && v.segs.size() <= ref_b.segs.size() && std::equal(v.segs.begin(), v.segs.end(), ref_b.segs.begin());
            check(prefix && (!rb.ok || v.segs.size() == ref_b.segs.size()), "kvfull: in every attempt the prompt ubatches of B are whole pieces of B alone");
        }

        if (!eligible) {
            n_inel += hold_ok;
            n_inv  += !hold_ok;
            if (!hold_ok) {
                inv_attempts += " " + std::to_string(attempt);
            }
            continue;
        }

        // the first draft-first position: a fact of the attempts before this one, not an inference (an attempt without a valid hold
        // may have been draft-first)
        if (n_inv == 0) {
            printf("kvfull: hold position %d is the first draft-first position of the range: the %d attempts before it were INELIGIBLE with a "
                    "valid hold\n", hold_pos, n_inel);
        } else {
            invalid(string_format("kvfull: hold position %d is draft-first, but attempts%s before it had no valid hold: the first draft-first "
                    "position is not established", hold_pos, inv_attempts.c_str()));
        }

        check(fc == std::vector<std::string>({ "draft 0" }), "kvfull: the only call that found no room is a draft call of A alone (B does not draft in its prompt)");
        if (!log_ok) {
            invalid("kvfull: the common log was not read up to its marker: its lines are not judged");
        } else {
            check(n_none == 1 && n_cleared == 0 && n_again == 0,
                    "kvfull: no idle slot can be cleared for it (both slots run requests): one \"no idle slot\" line, no slot cleared, no decode again");
        }
        check(!ra.ok && ra.err == "failed to draft" && rb.ok,
                "kvfull: A, the only owner of the failed draft call, ends with \"failed to draft\", B completes");
        return;
    }
    invalid(string_format("kvfull: no hold position from %d to %d had a draft call as its first call without room (%d ineligible, %d without a "
                "valid hold): not exercised", positions.front(), positions.back(), n_inel, n_inv));
}

// the valid positions of the qwen4.kpool_persist record (QKPP) in a state payload (src/llama-memory-hybrid-idx.cpp): (offset, position)
// per sequence; empty if the payload has none. The pooled keys of the pools that end before the position are valid.
static std::vector<std::pair<size_t, llama_pos>> kpool_valid_fields(const std::vector<uint8_t> & data) {
    const uint32_t magic = 0x50504b51; // "QKPP"
    for (size_t t = 0; t + 32 <= data.size(); t++) {
        uint32_t hdr[8];
        memcpy(&hdr[0], data.data() + t, sizeof(uint32_t));
        if (hdr[0] != magic) {
            continue;
        }
        memcpy(hdr, data.data() + t, sizeof(hdr));
        const uint32_t n = hdr[7];
        if (hdr[1] != 1 || n == 0 || n > 64 || hdr[2] != 5*sizeof(uint32_t) + n*2*sizeof(int32_t) || t + 32 + n*8 > data.size()) {
            continue;
        }
        std::vector<std::pair<size_t, llama_pos>> res;
        for (uint32_t i = 0; i < n; i++) {
            const size_t off = t + 32 + i*8 + 4;
            llama_pos pos;
            memcpy(&pos, data.data() + off, sizeof(pos));
            res.push_back({ off, pos });
        }
        return res;
    }
    return {};
}

// two state payloads of one sequence hold the same valid state at its n_pos positions: the bytes are equal except the valid positions of
// the kpool record, and those are >= n_pos in both (every pool of the kept positions is valid; a pool that would end later has no row
// in the state). why: the positions, or the first differing byte.
static bool same_seq_state(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b, llama_pos n_pos, std::string & why) {
    if (a.empty() || a.size() != b.size()) {
        why = string_format("sizes %zu, %zu", a.size(), b.size());
        return false;
    }
    const auto fa = kpool_valid_fields(a);
    const auto fb = kpool_valid_fields(b);
    bool ok = fa.size() == fb.size();
    auto ma = a;
    auto mb = b;
    for (size_t i = 0; ok && i < fa.size(); i++) {
        why += string_format(" kpool valid position %d, %d;", fa[i].second, fb[i].second);
        ok = fa[i].first == fb[i].first && fa[i].second >= n_pos && fb[i].second >= n_pos;
        memset(ma.data() + fa[i].first, 0, sizeof(llama_pos));
        memset(mb.data() + fb[i].first, 0, sizeof(llama_pos));
    }
    if (ok && ma != mb) {
        size_t k = 0;
        while (ma[k] == mb[k]) {
            k++;
        }
        why += string_format(" first differing byte at %zu of %zu", k, a.size());
        ok = false;
    }
    return ok;
}

// verify-full: two generating slots fill the KV cache in a step with drafts
static llama_tokens vfull_prompt(int s, int n_vocab) {
    return make_tokens(70, 8 + s, n_vocab);
}

struct vfull_run {
    bool started = false;

    test_server::stream_result r[2]; // slots 0 and 1
    std::string tail[2];             // the text of the last 8 tokens of slots 0 and 1

    // f >= 0: the next request of slot f after both requests (its prompt, all its sent tokens and 4 more)
    llama_tokens             prompt_f;       // the prompt of slot f
    test_server::result      next;           // the result of the next request
    slot_file                kept;           // its slot when its prompt started (set_prompt_start_hook): the state that it reuses
    int                      kept_slot = -1; // that slot
    std::vector<std::string> lines;          // the common log from the first requests to the end of the next one
    bool                     lines_ok = false;
};

// f >= 0: the next request of slot f, and the slot file of its slot when its prompt starts; stop: a stop string of slot f (empty: none)
static vfull_run run_verify_full_case(const common_params & params, int f, const std::string & stop, const char * name) {
    vfull_run res;

    // the hook runs on the server thread; it saves only the slot of the next request of slot f
    const std::string path = case_file(string_format("%s-slot%d.start.slot", name, f));
    std::remove(path.c_str());
    std::atomic<bool> armed(false);
    std::atomic<int>  kept_slot(-1);
    auto hook = [&](server_context & ctx) {
        ctx.set_prompt_start_hook([&](int id_slot, int /*id_task*/) {
            if (!armed.exchange(false)) {
                return std::string();
            }
            kept_slot = id_slot;
            return path;
        });
    };

    test_server srv;
    if (!srv.start(params, f >= 0 ? std::function<void(server_context &)>(hook) : nullptr)) {
        return res;
    }
    res.started = true;

    const int n_vocab = llama_vocab_n_tokens(srv.vocab);

    json data_0 = { { "n_predict", 100 }, { "temperature", 0.6 }, { "seed", 31 }, { "n_probs", 2 }, { "cache_prompt", true },
                    { "ignore_eos", true }, { "stream", true } };
    json data_1 = { { "n_predict", 100 }, { "temperature", 1.0 }, { "seed", 32 }, { "n_probs", 2 }, { "cache_prompt", true },
                    { "ignore_eos", true }, { "stream", true } };
    if (!stop.empty()) {
        (f == 0 ? data_0 : data_1)["stop"] = json::array({ stop });
    }

    take_ubatches();
    std::vector<std::string> lines_start;
    const bool log_ok = f < 0 || take_common_log(lines_start);
    auto rds = srv.post_together({ { 0, vfull_prompt(0, n_vocab), data_0 }, { 1, vfull_prompt(1, n_vocab), data_1 } });

    test_server::read_stream(*rds[0], res.r[0]);
    test_server::read_stream(*rds[1], res.r[1]);
    for (int s = 0; s < 2; s++) {
        const int n = (int) res.r[s].toks.size();
        for (int i = std::max(0, n - 8); i < n; i++) {
            char buf[256];
            const int len = llama_token_to_piece(srv.vocab, res.r[s].toks[i].tok, buf, sizeof(buf), 0, true);
            res.tail[s] += std::string(buf, std::max(0, len));
        }
    }

    // the state that slot f keeps is the state that its next request starts from (the last sent token is sampled, not decoded)
    if (f >= 0) {
        res.prompt_f = vfull_prompt(f, n_vocab);
        llama_tokens next = res.prompt_f;
        for (const auto & t : res.r[f].toks) {
            next.push_back(t.tok);
        }
        const llama_tokens add = make_tokens(4, 12 + f, n_vocab);
        next.insert(next.end(), add.begin(), add.end());
        const json data_next = { { "n_predict", 1 }, { "temperature", 0.0 }, { "cache_prompt", true } };
        armed = true;
        auto rd = srv.post(f, next, data_next);
        res.next     = test_server::wait(*rd);
        res.lines_ok = take_common_log(res.lines) && log_ok;
    }
    srv.stop();
    take_ubatches(name);
    if (f >= 0) {
        res.kept      = read_slot_file(path);
        res.kept_slot = kept_slot;
    }
    return res;
}

// verify-full: two slots generate together (100 tokens each) until the KV cache is full in a step with drafts: exactly one request
// fails with "Context size has been exceeded." (--ctx-exceed-fail-one), the other one completes. The reference: the same run in which
// the request of slot f stops at a stop string (the text of its last 8 tokens) after the same tokens, without a failure (a smaller
// n_predict would cut its last drafts). Seeds are fixed and both requests are posted in one push, but that does not make two runs the
// same: each run checks that slot f sends the same tokens again and that the other slot sends all its tokens.
// The state that slot f keeps after the failure is that of the reference. In both runs the other slot needs its room: slot f is saved to
// the prompt cache and cleared once, and the next request of slot f (its prompt, all sent tokens and 4 more) loads it from there. Its
// slot file when the prompt of that request starts (the prompt start hook: the rows past the reused prefix are removed, no row of the
// request is decoded) holds the prompt and all sent tokens but the last (the last one is sampled, not decoded), and its target state,
// context checkpoints, draft context state and speculative state are those of the reference, byte for byte; only the valid position of
// the kpool record of the target and draft states may differ, when both are at or after the kept positions (a ubatch of the other slot
// clears the stale marks of all sequences, so that position depends on when the state is saved). A SLOT_SAVE deferred to the release of
// slot f does not show this state: a decode call of the same step can clear the slot before it runs.
static void run_verify_full_kept(const common_params & params_in) {
    common_params params = base_params(params_in);
    params.cache_ram_mib     = 64;
    params.slot_select_reuse = true; // a cleared idle slot goes to the prompt cache

    const std::string full = "Context size has been exceeded.";

    const auto r = run_verify_full_case(params, -1, "", "verify-full: both slots");
    check(r.started, "verify-full: the server context loads the model");
    printf("verify-full: slot 0 %s (%zu tokens), slot 1 %s (%zu tokens)\n", r.r[0].ok ? "ok" : r.r[0].err.c_str(), r.r[0].toks.size(),
            r.r[1].ok ? "ok" : r.r[1].err.c_str(), r.r[1].toks.size());

    // exactly one request fails, with a full context, after it sent tokens; the other one sends all its tokens
    int f = -1;
    for (int s = 0; s < 2; s++) {
        if (!r.r[s].ok && r.r[s].err == full && !r.r[s].toks.empty() && r.r[1 - s].ok && r.r[1 - s].toks.size() == 100) {
            f = s;
        }
    }
    check(f >= 0, "verify-full: exactly one request fails with a full context after it sent tokens, the other one completes");
    if (f < 0) {
        return;
    }
    check(seq_numbers_ok(r.r[0]) && seq_numbers_ok(r.r[1]), "verify-full: the tokens of both requests carry n_decoded 1, 2, 3, ...");

    const int n_out = (int) r.r[f].toks.size();

    const auto rf  = run_verify_full_case(params, f, "", "verify-full-failure");
    const auto ref = run_verify_full_case(params, f, r.tail[f], "verify-full-reference");
    check(rf.started && ref.started, "verify-full: the server contexts load the model");

    // the end of each request
    check(!rf.r[f].ok && rf.r[f].err == full && first_diff(rf.r[f], r.r[f]) < 0 && rf.r[1 - f].ok && rf.r[1 - f].toks.size() == 100,
            string_format("verify-full: failure run: slot %d fails with \"%s\" after the same %d tokens, slot %d sends its 100 tokens", f, full.c_str(), n_out, 1 - f));
    check(ref.r[f].ok && ref.r[f].stop == STOP_TYPE_WORD && !r.tail[f].empty() && ref.r[f].stopping_word == r.tail[f] && first_diff(ref.r[f], r.r[f]) < 0 &&
            ref.r[1 - f].ok && ref.r[1 - f].toks.size() == 100,
            string_format("verify-full: reference: slot %d sends the same %d tokens and stops at its stop string (stop type %d, %s word), slot %d sends its 100 tokens",
                f, n_out, (int) ref.r[f].stop, ref.r[f].stopping_word == r.tail[f] ? "the same" : "another", 1 - f));

    // the kept state at the logical position n_prompt + n_out - 1: in the prompt cache once the other slot needed its room, then loaded
    // by the next request of slot f
    const auto & a = rf.kept;
    const auto & b = ref.kept;
    const size_t n_p    = rf.prompt_f.size();
    const size_t n_kept = n_p + n_out - 1;
    const std::string key_cleared = string_format("clearing slot %d with %zu tokens, the state is in the prompt cache", f, n_kept);
    auto path_str = [&](const vfull_run & v) {
        std::string loads;
        for (const auto & [slot, n] : cache_loads(v.lines)) {
            loads += string_format(" %d:%d", slot, n);
        }
        return string_format("log %s, %d cleared (%d of slot %d with %zu tokens), %d purged, loads [%s ], next request %s (n_cache %d)", v.lines_ok ? "read" : "NOT READ",
                count_lines(v.lines, k_clog_cleared), count_lines(v.lines, key_cleared), f, n_kept, count_lines(v.lines, k_clog_purged), loads.c_str(),
                v.next.ok ? "ok" : v.next.err.c_str(), v.next.n_cache);
    };
    auto path_ok = [&](const vfull_run & v) {
        return count_lines(v.lines, k_clog_cleared) == 1 && count_lines(v.lines, key_cleared) == 1 && count_lines(v.lines, k_clog_purged) == 0 &&
            cache_loads(v.lines) == std::vector<std::pair<int, int>>({ { f, (int) n_kept } }) && v.next.ok && v.next.n_cache == (int32_t) n_kept;
    };
    printf("verify-full: kept state of slot %d through the prompt cache: failure: %s; reference: %s\n", f, path_str(rf).c_str(), path_str(ref).c_str());
    if (!rf.lines_ok || !ref.lines_ok) {
        invalid("verify-full: kept state: the common log of a run was not read up to its marker: the way of the state through the prompt cache is not judged");
    } else {
        check(path_ok(rf) && path_ok(ref), string_format("verify-full: kept state: in both runs slot %d is saved to the prompt cache and cleared once when the other "
                    "slot needs its room (%zu tokens, no purge), and its next request loads it from there (one load of %zu tokens into slot %d) and reuses it", f, n_kept,
                    n_kept, f));
    }

    printf("verify-full: kept state of slot %d when the prompt of its next request started: failure: file %s, slot %d, %zu tokens, target %zu B, %zu checkpoints, "
            "draft %s (%zu B, spec %zu B); reference: file %s, slot %d, %zu tokens, target %zu B, %zu checkpoints, draft %s (%zu B, spec %zu B)\n", f,
            a.ok ? "ok" : a.err.c_str(), rf.kept_slot, a.tokens.size(), a.tgt.size(), a.ckpts.size(), a.has_draft ? "yes" : "no", a.dft.size(), a.spec.size(),
            b.ok ? "ok" : b.err.c_str(), ref.kept_slot, b.tokens.size(), b.tgt.size(), b.ckpts.size(), b.has_draft ? "yes" : "no", b.dft.size(), b.spec.size());

    // the states are compared only when both slot files hold the kept tokens: two empty states are not the same kept state
    bool tokens_ok = a.ok && b.ok && rf.kept_slot == f && ref.kept_slot == f && n_p == 70 && a.tokens.size() == n_kept && b.tokens.size() == n_kept;
    for (size_t i = 0; tokens_ok && i < n_kept; i++) {
        const llama_token exp = i < n_p ? rf.prompt_f[i] : r.r[f].toks[i - n_p].tok;
        tokens_ok = a.tokens[i] == exp && b.tokens[i] == exp;
    }
    check(tokens_ok, string_format("verify-full: kept state: both slot files of slot %d hold %zu tokens: the prompt and the first %d sent tokens", f, n_kept, n_out - 1));
    std::string why_tgt;
    const bool same_tgt = tokens_ok && same_seq_state(a.tgt, b.tgt, (llama_pos) n_kept, why_tgt);
    check(same_tgt, string_format("verify-full: kept state: the target state is that of the reference (%zu, %zu bytes;%s)", a.tgt.size(), b.tgt.size(), why_tgt.c_str()));

    bool ckpts_ok = tokens_ok && !a.ckpts.empty() && a.ckpts.size() == b.ckpts.size();
    for (size_t i = 0; ckpts_ok && i < a.ckpts.size(); i++) {
        const auto & x = a.ckpts[i];
        const auto & y = b.ckpts[i];
        ckpts_ok = x.n_tokens == y.n_tokens && x.pos_min == y.pos_min && x.pos_max == y.pos_max && x.tgt == y.tgt && x.dft == y.dft && x.spec == y.spec;
    }
    check(ckpts_ok, string_format("verify-full: kept state: the context checkpoints are those of the reference (%zu, %zu)", a.ckpts.size(), b.ckpts.size()));
    std::string why_dft;
    const bool same_dft = tokens_ok && a.has_draft && b.has_draft && same_seq_state(a.dft, b.dft, (llama_pos) n_kept, why_dft);
    check(same_dft, string_format("verify-full: kept state: the draft context state is that of the reference (%zu, %zu bytes;%s)", a.dft.size(), b.dft.size(), why_dft.c_str()));
    check(tokens_ok && a.has_draft && b.has_draft && !a.spec.empty() && a.spec == b.spec,
            string_format("verify-full: kept state: the speculative state is that of the reference (%zu, %zu bytes)", a.spec.size(), b.spec.size()));

    // negative controls of the comparison (not of the server): a copy of the reference with one byte changed in the middle (same length),
    // and a copy whose kpool valid position is below the kept positions, are not the same state
    if (!b.ok || b.tokens.size() != n_kept) {
        invalid("verify-full: kept state: the reference holds no kept state: the negative controls of the comparison are not run");
        return;
    }
    bool ctl = !b.tgt.empty() && !b.dft.empty() && !b.spec.empty();
    for (const auto * v : { &b.tgt, &b.dft }) {
        std::string w_why;
        auto w = *v;
        if (!w.empty()) {
            w[w.size() / 2] ^= 0x01;
        }
        ctl = ctl && !same_seq_state(*v, w, (llama_pos) n_kept, w_why);
        const auto f = kpool_valid_fields(*v);
        if (!f.empty()) {
            auto u = *v;
            const llama_pos low = (llama_pos) n_kept - 1;
            memcpy(u.data() + f[0].first, &low, sizeof(low));
            ctl = ctl && !same_seq_state(*v, u, (llama_pos) n_kept, w_why);
        }
    }
    auto spec = b.spec;
    if (!spec.empty()) {
        spec[spec.size() / 2] ^= 0x01;
    }
    ctl = ctl && spec != b.spec;
    check(ctl, "verify-full: kept state: a copy of the reference with one byte changed, or with a kpool valid position below the kept positions, is not the same state");
}

// verify-full: two generating slots fill the KV cache in a step with drafts
static void run_verify_full(const common_params & params_in) {
    common_params params = base_params(params_in);
    params.cache_ram_mib     = 64;
    params.slot_select_reuse = true; // a cleared idle slot goes to the prompt cache

    test_server srv;
    if (!srv.start(params)) {
        check(false, "verify-full: the server context loads the model");
        return;
    }
    const int n_vocab = llama_vocab_n_tokens(srv.vocab);

    const llama_tokens pa = make_tokens(70, 8, n_vocab);
    const llama_tokens pb = make_tokens(70, 9, n_vocab);
    const json data = { { "n_predict", 100 }, { "temperature", 0.0 }, { "cache_prompt", true }, { "ignore_eos", true }, { "stream", true },
                        { "return_tokens", true } };

    take_records();
    std::vector<std::string> lines;
    bool log_ok = take_common_log(lines);
    auto rda = srv.post(0, pa, data);
    auto rdb = srv.post(1, pb, data);
    const auto ra = test_server::wait(*rda);
    const auto rb = test_server::wait(*rdb);
    const auto recs  = take_records();
    const auto fc    = failed_calls(recs);
    log_ok = take_common_log(lines) && log_ok;
    const int n_cleared = count_lines(lines, k_clog_cleared);
    const int n_purged  = count_lines(lines, k_clog_purged);
    const int n_again   = count_lines(lines, k_clog_again);
    const int n_none    = count_lines(lines, k_clog_none);
    printf("verify-full: A %s (%zu tokens), B %s (%zu tokens); the calls that found no room: %s; slots cleared %d (saved) %d (purged), decoded again %d, "
            "no idle slot %d\n", ra.ok ? "ok" : ra.err.c_str(), ra.tokens.size(), rb.ok ? "ok" : rb.err.c_str(), rb.tokens.size(), join(fc).c_str(),
            n_cleared, n_purged, n_again, n_none);

    const std::string full = "Context size has been exceeded.";
    check(fc == std::vector<std::string>({ "target 0 1", "draft 1" }),
            "verify-full: the calls that found no room are a target call of A and B, then a draft call of B alone");
    check(!ra.ok && ra.err == full && !ra.tokens.empty() && rb.ok && rb.tokens.size() == 100,
            "verify-full: A, the first slot of the full target call, fails with \"Context size has been exceeded.\", B completes its 100 tokens");
    check(decoded_again(recs), "verify-full: the next call after the draft call of B without room is a draft call of the same rows that did not fail");
    const auto rr = retry_rows(lines);
    if (log_ok) {
        check(rr.size() == 1 && rr[0].first.size() == 16 && rr[0].first == rr[0].second,
                "verify-full: the rows decoded again are the rows of the first attempt (hash of the tokens, positions, sequences, flags and state bytes)");
    }
    if (!log_ok) {
        invalid("verify-full: the common log was not read up to its marker: its lines are not judged");
    } else {
        check(n_cleared == 1 && count_lines(lines, "clearing slot 0 with") == 1 && n_purged == 0 && n_again == 1 && n_none == 0,
                "verify-full: for it the idle slot of A (slot 0) is saved to the prompt cache and cleared, then the rows are decoded again (one line "
                "each, no purge, no \"no idle slot\" line)");
    }

    // A failed with a full context: its state up to its last accepted token (the last token it sent is sampled, not decoded) went to the
    // prompt cache when its slot was cleared, its next request loads it; B completed and kept its state
    const json data_next = { { "n_predict", 1 }, { "temperature", 0.0 }, { "cache_prompt", true } };
    for (int s = 0; s < 2; s++) {
        const auto & r0 = s == 0 ? ra : rb;
        llama_tokens next = s == 0 ? pa : pb;
        next.insert(next.end(), r0.tokens.begin(), r0.tokens.end());
        const llama_tokens add = make_tokens(4, 10 + s, n_vocab);
        next.insert(next.end(), add.begin(), add.end());
        std::vector<std::string> ln;
        const bool ok0 = take_common_log(ln);
        auto rd = srv.post(-1, next, data_next);
        const auto r = test_server::wait(*rd);
        const bool ok1 = take_common_log(ln);
        const int32_t n_kept = (int32_t) ((s == 0 ? pa : pb).size() + r0.tokens.size()) - 1;
        if (s == 0) {
            check(!r0.tokens.empty() && r.ok && r.n_cache >= n_kept,
                    string_format("verify-full: A failed after %zu output tokens, its state comes back from the prompt cache: the next prompt reuses %d tokens (got %d)",
                        r0.tokens.size(), n_kept, r.n_cache));
            std::vector<std::pair<int, int>> loads;
            if (!ok0 || !ok1) {
                invalid("verify-full: the common log of A's next request was not read up to its marker: the load is not judged");
            } else if (!cache_loads(ln, loads)) {
                invalid("verify-full: a load line of A's next request does not have the form of the server's line: the load is not judged");
            } else {
                check(r.ok && loads == std::vector<std::pair<int, int>>({ { r.id_slot, n_kept } }),
                        string_format("verify-full: A's next request loads one state of %d tokens from the prompt cache into its slot", n_kept));
            }
        } else {
            check(r0.ok && r.ok && r.n_cache >= n_kept,
                    string_format("verify-full: B completed %zu output tokens and kept its state: the next prompt reuses %d tokens (got %d)",
                        r0.tokens.size(), n_kept, r.n_cache));
        }
    }

    srv.stop();
}

// abort: one decode call of the target context is aborted (ret 2, the call may be processed in part)
static std::atomic<bool> g_abort_armed(false);

static bool abort_once(void * /*data*/) {
    return g_abort_armed.exchange(false);
}

static void run_abort(const common_params & params_in) {
    test_server srv;
    if (!srv.start(base_params(params_in), [](server_context & ctx) { llama_set_abort_callback(ctx.get_llama_context(), abort_once, nullptr); })) {
        check(false, "abort: the server context loads the model");
        return;
    }
    const int n_vocab = llama_vocab_n_tokens(srv.vocab);

    json data_gen = { { "n_predict", 64 }, { "temperature", 0.0 }, { "cache_prompt", false }, { "ignore_eos", true }, { "stream", true } };
    auto rda = srv.post(0, make_tokens(20, 12, n_vocab), data_gen);
    test_server::result ea;
    check(test_server::first_token(*rda, ea), "abort: A generates");

    auto rdb = srv.post(1, make_tokens(70, 13, n_vocab), data_prompt);
    g_abort_armed = true;

    const auto ra = test_server::wait(*rda, ea);
    const auto rb = test_server::wait(*rdb);
    printf("abort: A %s, B %s, armed %d\n", ra.ok ? "ok" : ra.err.c_str(), rb.ok ? "ok" : rb.err.c_str(), (int) g_abort_armed.load());
    check(!g_abort_armed, "abort: a decode call was aborted");
    check(ra.ok != rb.ok && (ra.ok ? rb : ra).err == "Decode aborted.", "abort: the request of the aborted call fails with \"Decode aborted.\", the other one completes");

    auto rd = srv.post(1, make_tokens(30, 14, n_vocab), data_prompt);
    check(test_server::wait(*rd).ok, "abort: the server completes the next request");

    srv.stop();
}

// fail-tail: the prompt of B (slot 0, 38 tokens) is one run of 18 tokens up to its checkpoint break 20 tokens before its end, decoded in
// calls of 16 and 2 tokens (a short last piece is a call of its own, see server_sched_call_size()); the prompt of C2 (slot 1) follows in
// the same batch while C1 (slot 2) generates. The first call of B fails: its target call or its MTP mirror is aborted. Then B fails
// alone: no later target or draft row of B, its empty state stays empty, the next call is the prompt of C2, and C1 and C2 send the
// same tokens with the same probabilities as without B.
static const int fail_n_b = 38;

// the slots of B (its children follow), C2 and C1, and n_cmpl of B
struct fail_cfg {
    int seq_b  = 0;
    int seq_c2 = 1;
    int seq_c1 = 2;
    int n_cmpl = 1;
};

struct fail_run {
    bool started = false;
    bool held    = false;
    int  n_fired = 0;

    test_server::result        rb;
    test_server::stream_result rc1;
    test_server::stream_result rc2;

    // the tasks of B (the parent first, then its children) as the server ended them, the slots after the requests, the server trace
    std::vector<test_server::member>        members;
    std::vector<std::tuple<bool, int, int>> slots;
    std::vector<std::string>                trace;

    std::vector<ub_rec> recs; // with the input batches of the calls

    llama_pos pos_max_tgt = -2; // of B after the requests
    llama_pos pos_max_dft = -2;

    // the target and draft states of C1 and C2 after the requests (llama_state_seq_get_data), and their positions
    std::vector<uint8_t> st_tgt[2];
    std::vector<uint8_t> st_dft[2];
    llama_pos            n_pos[2] = { 0, 0 };
};

// FAIL_MIRROR_LAST: the MTP mirror of the call with the last prompt row of B (its target call is done)
enum fail_fault { FAIL_NONE, FAIL_TARGET, FAIL_MIRROR, FAIL_MIRROR_LAST };

// run: the name of the run in the case tag (fail-tail, fail-group); the trace file and the dump name it 'fail-tail: <run>' in both cases,
// the lines that the run prints name it '<tag>: <run>'
static fail_run run_fail_case(const common_params & params, const fail_cfg & cfg, bool with_b, fail_fault fault, const char * tag,
        const std::string & run, int seed_b = 23) {
    const int fail_seq_b  = cfg.seq_b;
    const int fail_seq_c2 = cfg.seq_c2;
    const int fail_seq_c1 = cfg.seq_c1;

    const std::string name  = "fail-tail: " + run;
    const std::string label = std::string(tag) + ": " + run;

    fail_run res;


    std::string trace_name = name;
    for (char & c : trace_name) {
        c = c == ' ' || c == ':' || c == ',' ? '-' : c;
    }
    server_trace trace(trace_name);
    test_server srv;
    if (!srv.start(params, set_abort_callbacks)) {
        trace.finish();
        return res;
    }
    res.started = true;

    const int n_vocab = llama_vocab_n_tokens(srv.vocab);

    llama_context * ctx_tgt = srv.ctx.get_llama_context();
    llama_context * ctx_dft = srv.ctx.get_llama_context_dft();

    // after the server loads: a batch that it decodes while it loads must not arm the fault
    set_fault(fault == FAIL_MIRROR || fault == FAIL_MIRROR_LAST, fault == FAIL_NONE ? -1 : fail_seq_b, fault == FAIL_MIRROR_LAST ? fail_n_b - 1 : 0);

    const json data_c1 = { { "n_predict", 48 }, { "temperature", 0.6 }, { "seed", 11 }, { "n_probs", 2 }, { "cache_prompt", false },
                           { "ignore_eos", true }, { "stream", true } };
    const json data_c2 = { { "n_predict", 8 },  { "temperature", 1.0 }, { "seed", 22 }, { "n_probs", 2 }, { "cache_prompt", false },
                           { "ignore_eos", true }, { "stream", true } };

    // hold the server in the target call of C1 at position 24, post B and C2, then let it go on: B and C2 start in the next step
    set_hold_at(fail_seq_c1, 24);
    take_ubatches();
    take_bind_stats();
    auto rd_c1 = srv.post(fail_seq_c1, make_tokens(20, 21, n_vocab), data_c1);
    res.held = wait_holding();

    std::vector<std::tuple<int, llama_tokens, json>> reqs;
    reqs.emplace_back(fail_seq_c2, make_tokens(50, 22, n_vocab), data_c2);
    if (with_b) {
        json data_b = data_prompt;
        data_b["n_cmpl"] = cfg.n_cmpl;
        reqs.emplace_back(fail_seq_b, make_tokens(fail_n_b, seed_b, n_vocab), data_b);
    }
    auto rds = srv.post_together(reqs);
    set_hold_at(-1, 0);

    test_server::read_stream(*rds.front(), res.rc2);
    test_server::read_stream(*rd_c1, res.rc1);
    if (with_b) {
        // the ids of B: the parent, then the children in order
        std::vector<int> ids(rds.back()->id_tasks.begin(), rds.back()->id_tasks.end());
        std::sort(ids.begin(), ids.end());
        res.members = test_server::read_members(*rds.back(), ids);
        const auto & mp = res.members[0];
        res.rb.ok  = mp.n_final == 1 && mp.n_err == 0;
        res.rb.err = mp.err;
    }
    res.slots = srv.get_slots();

    // the loop thread is joined before the records and the states are read
    srv.stop();
    res.trace   = trace.finish();
    res.recs    = take_ubatches(name.c_str(), true);
    res.n_fired = g_n_fired;
    // the records name the context of each call only when the abort callbacks bound every decode call of the run (bind_call()); the
    // checks of run_fail_tail() read every input batch as a call that decoded its rows, so a call that found no memory slot (rc 1: none
    // of its rows was decoded) leaves them without evidence too
    {
        const bind_stats b = take_bind_stats();
        int n_unbound = 0;
        int n_failed  = 0;
        for (const auto & r : res.recs) {
            n_unbound += r.input && !r.failed && r.role == UB_ROLE_NONE;
            n_failed  += r.input && r.failed;
        }
        const char * fault_call = b.fault_role == UB_ROLE_NONE ? "none" : b.fault_role == UB_ROLE_TARGET ? "target" :
                                  b.fault_dev ? "draft, h rows on the device: yes" : "draft, h rows on the device: no";
        printf("%s: the decode calls bound to their context by its abort callback: target %d, draft %d (%d with the h rows on the device), "
                "%d conflicts, %d not bound, %d without a memory slot; the call that the fault stopped: %s\n", label.c_str(), b.n_target,
                b.n_draft, b.n_dev_rows, b.n_conflicts, n_unbound, n_failed, fault_call);
        if (b.n_conflicts > 0 || n_unbound > 0 || n_failed > 0) {
            invalid(string_format("%s: the records do not name the context of every call (%d conflicts%s, %d calls not bound, %d calls "
                    "without a memory slot)", label.c_str(), b.n_conflicts, b.first.empty() ? "" : (", first: " + b.first).c_str(), n_unbound,
                    n_failed));
        }
    }
    for (int sq = fail_seq_b; with_b && sq < fail_seq_b + cfg.n_cmpl; sq++) {
        res.pos_max_tgt = std::max(res.pos_max_tgt, llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), sq));
        res.pos_max_dft = std::max(res.pos_max_dft, ctx_dft ? llama_memory_seq_pos_max(llama_get_memory(ctx_dft), sq) : -2);
    }
    for (int i = 0; i < 2; i++) {
        const int sq = i == 0 ? fail_seq_c1 : fail_seq_c2;
        res.n_pos[i] = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), sq) + 1;
        res.st_tgt[i].resize(llama_state_seq_get_size_ext(ctx_tgt, sq, LLAMA_STATE_SEQ_FLAGS_NONE));
        res.st_tgt[i].resize(llama_state_seq_get_data_ext(ctx_tgt, res.st_tgt[i].data(), res.st_tgt[i].size(), sq, LLAMA_STATE_SEQ_FLAGS_NONE));
        if (ctx_dft) {
            res.st_dft[i].resize(llama_state_seq_get_size_ext(ctx_dft, sq, LLAMA_STATE_SEQ_FLAGS_NONE));
            res.st_dft[i].resize(llama_state_seq_get_data_ext(ctx_dft, res.st_dft[i].data(), res.st_dft[i].size(), sq, LLAMA_STATE_SEQ_FLAGS_NONE));
        }
    }

    set_fault(false, -1, 0);
    set_hold_at(-1, 0);

    return res;
}

// the states of C1 and C2 of a run against the run without B, by layer and position (defined with the state parser below)
static void print_fail_states(const char * tag, const char * arm, const fail_run & r, const fail_run & ref);
static bool same_state_rows(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b, size_t skip, bool two_part, int32_t seq_a, int32_t seq_b,
        llama_pos n_pos, std::string & desc);

static void check_tag(const char * tag, bool ok, const std::string & what) {
    check(ok, std::string(tag) + what.substr(what.find(':')));
}

// a message of the server in the output lines of fail-tail and fail-group: the two these cases expect by name (the checks compare the
// text), any other one as it is. The output of a run on a device is scanned for crash words, and "Decode aborted." (the answer of the
// server when the abort callback stopped a decode call) is not a crash
static std::string fail_msg_str(const std::string & msg) {
    if (msg == "Decode aborted.") {
        return "the decode abort";
    }
    if (msg == "failed to process speculative batch") {
        return "the speculative batch failure";
    }
    return msg;
}

static void run_fail_tail(const common_params & params_in, const fail_cfg & cfg, const char * tag) {
    common_params params = base_params(params_in);
    params.n_parallel = cfg.seq_c1 + 1;
    params.n_batch    = 64;

    const int fail_seq_b  = cfg.seq_b;
    const int fail_seq_c2 = cfg.seq_c2;

    // without B twice (the runs are deterministic), and with B without a fault (the arrangement of the calls of B)
    const auto ref  = run_fail_case(params, cfg, false, FAIL_NONE, tag, "C1 and C2 without B");
    const auto ref2 = run_fail_case(params, cfg, false, FAIL_NONE, tag, "C1 and C2 without B, again");
    const auto ctl  = run_fail_case(params, cfg, true,  FAIL_NONE, tag, "B, C1 and C2, no fault");

    check_tag(tag, ref.started && ref2.started && ctl.started, "fail-tail: the server contexts load the model");
    check_tag(tag, ref.held && ref2.held && ctl.held, "fail-tail: the server was held in a target call of C1 while the requests were posted");
    check_tag(tag, ref.rc1.ok && ref.rc2.ok && ref.rc1.toks.size() == 48 && ref.rc2.toks.size() == 8, "fail-tail: without B, C1 and C2 complete");
    check_tag(tag, first_diff(ref.rc1, ref2.rc1) < 0 && first_diff(ref.rc2, ref2.rc2) < 0,
            "fail-tail: without B, two runs send the same tokens and probabilities (negative control)");
    check_tag(tag, ctl.rb.ok && ctl.n_fired == 0, "fail-tail: with B and no fault, B (the parent) completes");

    // the arrangement: the first target calls of B are 16 and 2 tokens, the next target call is the prompt of C2 (one batch)
    {
        std::vector<size_t> calls;
        for (size_t i = 0; i < ctl.recs.size(); i++) {
            if (ctl.recs[i].input && !ctl.recs[i].draft && rows_of(ctl.recs[i], fail_seq_b).second > 0) {
                calls.push_back(i);
            }
        }
        bool other0 = false;
        bool other1 = false;
        const bool ok = calls.size() >= 2 &&
            rows_of(ctl.recs[calls[0]], fail_seq_b, &other0) == std::make_pair((llama_pos) 0, 16) && !other0 &&
            calls[1] == next_target_call(ctl.recs, calls[0]) &&
            rows_of(ctl.recs[calls[1]], fail_seq_b, &other1) == std::make_pair((llama_pos) 16, 2) && !other1;
        const size_t next = calls.size() >= 2 ? next_target_call(ctl.recs, calls[1]) : ctl.recs.size();
        check_tag(tag, ok && next < ctl.recs.size() && rows_of(ctl.recs[next], fail_seq_c2).first == 0,
                "fail-tail: with B and no fault, B's prompt starts with target calls of 16 and 2 tokens, then the prompt of C2 in the same batch");
    }

    // the tasks of B as the server ended them (read without the reader, which cancels the other tasks after an error) and its slots
    auto members_str = [](const fail_run & r) {
        std::string res;
        for (const auto & m : r.members) {
            res += string_format(" task %d: %d errors (%s), %d tokens, %d finals;", m.id_task, m.n_err, fail_msg_str(m.err).c_str(), m.n_tokens, m.n_final);
        }
        return res;
    };
    printf("fail-tail: %s: no fault: B:%s\n", tag, members_str(ctl).c_str());
    {
        bool ok = (int) ctl.members.size() == cfg.n_cmpl;
        for (const auto & m : ctl.members) {
            ok = ok && m.n_final == 1 && m.n_err == 0;
        }
        int n_copy = 0;
        for (int c = 1; c < cfg.n_cmpl; c++) {
            n_copy += (int) trace_copies(ctl.trace, fail_seq_b + c).size();
        }
        check_tag(tag, ok && n_copy == cfg.n_cmpl - 1, string_format("fail-tail: with B and no fault, every task of B ends once with its result, %d copies to the children", n_copy));
    }

    for (const fail_fault fault : { FAIL_TARGET, FAIL_MIRROR, FAIL_MIRROR_LAST }) {
        const char * arm = fault == FAIL_TARGET ? "target abort" : fault == FAIL_MIRROR ? "mirror abort" : "mirror abort of the last prompt row";
        const auto r = run_fail_case(params, cfg, true, fault, tag, arm);
        const bool is_last = fault == FAIL_MIRROR_LAST;

        check_tag(tag, r.started && r.held, string_format("fail-tail: %s: the server context loads the model and was held", arm));
        check_tag(tag, r.n_fired == 1, string_format("fail-tail: %s: the fault stopped one call (%d)", arm, r.n_fired));

        const std::string err = fault == FAIL_TARGET ? "Decode aborted." : "failed to process speculative batch";
        printf("fail-tail: %s: B %s, C1 %s (%zu tokens), C2 %s (%zu tokens), B pos_max target %d draft %d\n", arm,
                r.rb.ok ? "ok" : fail_msg_str(r.rb.err).c_str(), r.rc1.ok ? "ok" : fail_msg_str(r.rc1.err).c_str(), r.rc1.toks.size(),
                r.rc2.ok ? "ok" : fail_msg_str(r.rc2.err).c_str(), r.rc2.toks.size(), r.pos_max_tgt, r.pos_max_dft);
        const bool b_err = !r.rb.ok && r.rb.err == err;
        check_tag(tag, b_err, string_format("fail-tail: %s: B fails with %s (message match %s)", arm, fail_msg_str(err).c_str(),
                b_err ? "ok" : r.rb.ok ? "no, B completed" : ("no, B: " + fail_msg_str(r.rb.err)).c_str()));

        // the faulted call: the first 16 rows of B alone, or the rows up to its last prompt row
        size_t k = r.recs.size();
        for (size_t i = 0; i < r.recs.size(); i++) {
            if (r.recs[i].fault) {
                k = i;
                break;
            }
        }
        bool other = false;
        const auto rows_k = k < r.recs.size() ? rows_of(r.recs[k], fail_seq_b, &other) : std::make_pair((llama_pos) -1, 0);
        check_tag(tag, k < r.recs.size() && r.recs[k].draft == (fault != FAIL_TARGET) && !other &&
                (is_last ? rows_k.first + rows_k.second == fail_n_b : rows_k == std::make_pair((llama_pos) 0, 16)),
                string_format("fail-tail: %s: the fault hit the call of %s (rows %d+%d)", arm, is_last ? "the last prompt rows of B" : "the first 16 rows of B",
                    rows_k.first, rows_k.second));

        // after the faulted call: no row of B or of its children in a target or draft call or ubatch
        size_t j = k + 1;
        while (j < r.recs.size() && !r.recs[j].input) {
            j++;
        }
        int n_rows_b = 0;
        for (size_t i = j; i < r.recs.size(); i++) {
            for (int c = 0; c < cfg.n_cmpl; c++) {
                n_rows_b += rows_of(r.recs[i], fail_seq_b + c).second;
            }
        }
        check_tag(tag, k < r.recs.size() && n_rows_b == 0, string_format("fail-tail: %s: no target or draft row of B or of its children after the failed call (%d rows)", arm, n_rows_b));

        // the next target call is the prompt of C2: the rows of the same batch after B are not skipped
        if (!is_last) {
            const size_t next = k < r.recs.size() ? next_target_call(r.recs, k) : r.recs.size();
            bool other_c2 = false;
            check_tag(tag, next < r.recs.size() && rows_of(r.recs[next], fail_seq_c2, &other_c2).first == 0 && !other_c2,
                    string_format("fail-tail: %s: the next target call after the failure is the prompt of C2", arm));
        }

        check_tag(tag, r.pos_max_tgt == -1 && r.pos_max_dft == -1,
                string_format("fail-tail: %s: the state of B is empty in the target and in the draft (pos_max %d, %d)", arm, r.pos_max_tgt, r.pos_max_dft));

        // each task of B: one error with the message of the failed call, no token, no final result; one failure line of the server for
        // it; no copy of the state to a child and no call with rows of a child; the slots of B are idle
        printf("fail-tail: %s: B:%s\n", arm, members_str(r).c_str());
        bool members_ok = (int) r.members.size() == cfg.n_cmpl;
        for (const auto & m : r.members) {
            members_ok = members_ok && m.n_err == 1 && m.err == err && m.n_tokens == 0 && m.n_final == 0 &&
                trace_task_lines(r.trace, m.id_task, "this request fails with the other requests of its decode call") == 1;
        }
        check_tag(tag, members_ok, string_format("fail-tail: %s: every task of B gets one error from the server, no token, no final result, one failure line", arm));
        int n_copy = 0;
        int n_child_calls = 0;
        for (int c = 1; c < cfg.n_cmpl; c++) {
            n_copy += (int) trace_copies(r.trace, fail_seq_b + c).size();
            for (const auto & call : trace_calls(r.trace)) {
                n_child_calls += call.runs.find(string_format(" %d:", fail_seq_b + c)) != std::string::npos ? 1 : 0;
            }
        }
        bool idle = (int) r.slots.size() > fail_seq_b + cfg.n_cmpl - 1;
        for (int c = 0; idle && c < cfg.n_cmpl; c++) {
            idle = !std::get<0>(r.slots[fail_seq_b + c]);
        }
        check_tag(tag, n_copy == 0 && n_child_calls == 0 && idle,
                string_format("fail-tail: %s: no copy to a child (%d), no call with rows of a child (%d), the slots of B are idle", arm, n_copy, n_child_calls));

        const int d1 = first_diff(r.rc1, ref.rc1);
        const int d2 = first_diff(r.rc2, ref.rc2);
        check_tag(tag, r.rc1.ok && r.rc2.ok && r.rc1.toks.size() == 48 && r.rc2.toks.size() == 8 && seq_numbers_ok(r.rc1) && seq_numbers_ok(r.rc2),
                string_format("fail-tail: %s: C1 and C2 send all their tokens, with n_decoded 1, 2, 3, ...", arm));
        if (is_last && !sched_gpu()) {
            // Freed cells of B can precede older rows of C. Change only B's content, keeping the same holes in the CPU reduction.
            check_tag(tag, same_choices(r.rc1, ref.rc1) && same_choices(r.rc2, ref.rc2),
                    string_format("fail-tail: after the last mirror abort C1 and C2 keep the tokens and candidate order without B (first bit difference C1 %d, C2 %d)", d1, d2));
            const auto alt = run_fail_case(params, cfg, true, fault, tag, "last mirror abort with different B", 24);
            check_tag(tag, alt.started && alt.held && alt.n_fired == 1 && !alt.rb.ok && alt.rb.err == err &&
                    alt.pos_max_tgt == -1 && alt.pos_max_dft == -1, "fail-tail: the alternate B failed at the same fault and was cleared");
            check_tag(tag, alt.rc1.ok && alt.rc2.ok && first_diff(r.rc1, alt.rc1) < 0 && first_diff(r.rc2, alt.rc2) < 0,
                    "fail-tail: changing B does not change any token or probability of C1 or C2");
            for (int i = 0; i < 2; ++i) {
                const int32_t seq = i == 0 ? cfg.seq_c1 : cfg.seq_c2;
                std::string dt, dd;
                check_tag(tag, r.n_pos[i] == ref.n_pos[i] && same_state_rows(r.st_tgt[i], alt.st_tgt[i], 8, true, seq, seq, ref.n_pos[i], dt) &&
                        same_state_rows(r.st_dft[i], alt.st_dft[i], 8, true, seq, seq, ref.n_pos[i], dd),
                        string_format("fail-tail: C%d keeps its own target and draft positions of the run without B", i + 1));
                check_tag(tag, r.n_pos[i] > 0 && r.n_pos[i] == alt.n_pos[i] && !r.st_tgt[i].empty() && !r.st_dft[i].empty() &&
                        r.st_tgt[i] == alt.st_tgt[i] && r.st_dft[i] == alt.st_dft[i],
                        string_format("fail-tail: changing B leaves the target and draft states of C%d byte-identical", i + 1));
            }
        } else {
            check_tag(tag, d1 < 0 && d2 < 0, string_format("fail-tail: %s: C1 and C2 send the tokens and probabilities of the run without B (first diff C1 %d, C2 %d)", arm, d1, d2));
        }
        print_fail_states(tag, arm, r, ref);
    }
    print_fail_states(tag, "no fault", ctl, ref);
    print_fail_states(tag, "without B, again", ref2, ref);
}

// fork: a request with n_cmpl 2 (the parent in slot 0, the child in slot 1). The child gets a copy of the state of the parent after the
// call that decoded the last prompt row of the parent, and samples that row with its own seed (seed + 1).
static llama_tokens fork_prompt(int n_vocab) {
    return make_tokens(10, 41, n_vocab);
}

// the first tokens of the prompt alone with a seed, in a server of its own
static test_server::stream_result fork_solo(const common_params & params, const json & data, uint32_t seed) {
    test_server::stream_result res;
    test_server srv;
    if (!srv.start(params)) {
        res.err = "no model";
        return res;
    }
    json d = data;
    d["seed"] = seed;
    auto rd = srv.post(0, fork_prompt(llama_vocab_n_tokens(srv.vocab)), d);
    test_server::read_stream(*rd, res);
    srv.stop();
    return res;
}

static void run_fork(const common_params & params_in) {
    common_params params = base_params(params_in);
    params.n_parallel = 3;

    // the copy waits for the last prompt row: A (slot 2) generates, the parent arrives meanwhile; its prompt (10 tokens) ends with the
    // run of 4 tokens before its end, decoded in a batch after the generated tokens of A
    // greedy: the parent and the child have the same state and the same rows in each call, so they send the same tokens and probabilities
    {
        const json data = { { "n_predict", 6 }, { "temperature", 0.0 }, { "n_probs", 2 }, { "cache_prompt", false }, { "ignore_eos", true },
                            { "stream", true } };

        set_fault(false, -1, 0);

        server_trace trace("fork");
        test_server srv;
        if (!srv.start(params, set_abort_callbacks)) {
            trace.finish();
            check(false, "fork: the server context loads the model");
            return;
        }
        const int n_vocab = llama_vocab_n_tokens(srv.vocab);

        set_hold_at(2, 24);
        g_n_pos_err = 0;
        take_ubatches();

        const json data_a = { { "n_predict", 40 }, { "temperature", 0.6 }, { "seed", 41 }, { "cache_prompt", false }, { "ignore_eos", true },
                              { "stream", true } };
        auto rda = srv.post(2, make_tokens(20, 42, n_vocab), data_a);
        const bool held = wait_holding();

        json data_p = data;
        data_p["seed"] = 51;
        data_p["n_cmpl"] = 2;
        auto rdp = std::move(srv.post_together({ { 0, fork_prompt(n_vocab), data_p } }).front());
        set_hold_at(-1, 0);

        std::vector<test_server::stream_result> rp(2);
        test_server::read_streams(*rdp, rp);
        test_server::stream_result ra;
        test_server::read_stream(*rda, ra);

        srv.stop();
        const auto recs = take_ubatches("fork: parent next to a generating A", true);
        set_hold_at(-1, 0);
        const auto lines = trace.finish();

        printf("fork: A %s, parent %s, child %s, position errors %d\n", ra.ok ? "ok" : ra.err.c_str(), rp[0].ok ? "ok" : rp[0].err.c_str(),
                rp[1].ok ? "ok" : rp[1].err.c_str(), (int) g_n_pos_err);
        check(held, "fork: the server was held in a call of A while the request was posted");

        // the last run of the parent (positions 6..9) came right after a call of the generated tokens of A
        bool after_a = false;
        for (size_t i = 0; i < recs.size(); i++) {
            if (recs[i].input && !recs[i].draft && rows_of(recs[i], 0) == std::make_pair((llama_pos) 6, 4)) {
                for (size_t j = i; j-- > 0; ) {
                    if (recs[j].input && !recs[j].draft) {
                        bool other = false;
                        after_a = rows_of(recs[j], 2, &other).second > 0 && !other;
                        break;
                    }
                }
            }
        }
        check(after_a, "fork: the last prompt run of the parent was decoded after a call of the generated tokens of A");

        // the trace of the server: the call of the last prompt run of the parent (slot 0, 4 rows) is in the same outer batch as an earlier
        // call that holds only generated rows of A (slot 2), and the state goes to the child (slot 1) once, after that call and before the
        // next one
        {
            const auto calls  = trace_calls(lines);
            const auto copies = trace_copies(lines, 1);
            int i_last = -1;
            int n_last = 0;
            for (int i = 0; i < (int) calls.size(); i++) {
                if (calls[i].runs == " 0:4p") {
                    i_last = i;
                    n_last++;
                }
            }
            bool gen_a = false;
            for (int i = 0; i_last >= 0 && i < i_last; i++) {
                const auto & c = calls[i];
                const bool only_a = c.runs.rfind(" 2:", 0) == 0 && c.runs.back() == 'g' && c.runs.find(' ', 1) == std::string::npos;
                gen_a = gen_a || (c.batch == calls[i_last].batch && c.off < calls[i_last].off && only_a);
            }
            const size_t line_last = i_last >= 0 ? calls[i_last].line : 0;
            const size_t line_next = i_last >= 0 && i_last + 1 < (int) calls.size() ? calls[i_last + 1].line : lines.size();
            printf("fork: trace: %zu lines, %zu decode calls, last prompt run of the parent: call %d (batch %d, off %d of %d), copies to the child at lines",
                    lines.size(), calls.size(), i_last, i_last >= 0 ? calls[i_last].batch : -1, i_last >= 0 ? calls[i_last].off : -1,
                    i_last >= 0 ? calls[i_last].n_all : -1);
            for (const size_t l : copies) {
                printf(" %zu", l);
            }
            printf(" (call line %zu, next call line %zu)\n", line_last, line_next);
            check(n_last == 1 && gen_a, "fork: trace: the last prompt run of the parent is a call of its own after a call of the generated rows of A in the same outer batch");
            check(copies.size() == 1 && i_last >= 0 && copies[0] > line_last && copies[0] < line_next,
                    "fork: trace: the state goes to the child once, after the call of the last prompt run of the parent and before the next call");
        }
        check(g_n_pos_err == 0, "fork: no decode call was refused for inconsistent positions");
        check(ra.ok && rp[0].ok && rp[1].ok, "fork: A, the parent and the child complete");
        const int d = first_diff(rp[0], rp[1]);
        check(rp[0].toks.size() == 6 && d < 0,
                string_format("fork: greedy, the parent and the child send the same tokens and probabilities (first diff %d)", d));
    }

    // the two seeds of the prompt alone whose first tokens differ, from 61 on, 0 if none (in a server of its own each)
    auto two_seeds = [](const common_params & p, const json & data, test_server::stream_result & solo_p, test_server::stream_result & solo_c) {
        for (uint32_t s = 61; s < 71; s++) {
            solo_p = fork_solo(p, data, s);
            solo_c = fork_solo(p, data, s + 1);
            if (solo_p.ok && solo_c.ok && !solo_p.toks.empty() && !solo_c.toks.empty() && solo_p.toks[0].tok != solo_c.toks[0].tok) {
                return s;
            }
        }
        return 0u;
    };

    // the first tokens of the parent and the child of one request with n_cmpl 2
    auto fork_pair = [](const common_params & p, const json & data, uint32_t seed, std::vector<test_server::stream_result> & r) {
        test_server srv;
        if (!srv.start(p)) {
            return false;
        }
        json d = data;
        d["seed"] = seed;
        d["n_cmpl"] = 2;
        auto rd = std::move(srv.post_together({ { 0, fork_prompt(llama_vocab_n_tokens(srv.vocab)), d } }).front());
        test_server::read_streams(*rd, r);
        srv.stop();
        return r[0].ok && r[1].ok && !r[0].toks.empty() && !r[1].toks.empty();
    };

    // a backend sampler of the target is in the graph of every ubatch, also of the other requests: under the switch the server does not
    // start with --backend-sampling; without the switch the child gets the token that the backend sampler of the parent sampled
    {
        common_params params_bs = params;
        params_bs.sampling.backend_sampling = true;

        {
            common_params p = params_bs;
            p.sched_invariant = true;
            const std::string want = "--sched-invariant: backend sampling of the target (--backend-sampling) is not supported with --sched-invariant";
            server_trace trace("fork-backend-sampling-start");
            bool started = false;
            {
                test_server srv;
                started = srv.start(p);
                if (started) {
                    auto rd = srv.post(0, fork_prompt(llama_vocab_n_tokens(srv.vocab)), data_prompt);
                    test_server::wait(*rd);
                }
                srv.stop();
            }
            const auto lines = trace.finish();
            const bool line = std::any_of(lines.begin(), lines.end(), [&](const std::string & l) { return l.find(want) != std::string::npos; });
            check(!started && line, string_format("fork: the switch with a backend sampler (--backend-sampling): the server does not start, \"%s\" (started %d, line %d)",
                        want.c_str(), (int) started, (int) line));
        }

        common_params p_off = params_bs;
        p_off.sched_invariant = false;

        const json data = { { "n_predict", 1 }, { "temperature", 1.0 }, { "n_probs", 2 }, { "post_sampling_probs", true }, { "cache_prompt", false },
                            { "backend_sampling", true }, { "stream", true } };

        test_server::stream_result solo_p;
        test_server::stream_result solo_c;
        const uint32_t seed = two_seeds(p_off, data, solo_p, solo_c);
        check(seed != 0, "fork: switch off, backend sampler: two seeds give different first tokens for the prompt alone");
        if (seed != 0) {
            // the witness that the path is real: without the switch the child repeats the token of the parent
            std::vector<test_server::stream_result> r(2);
            const bool ok = fork_pair(p_off, data, seed, r);
            printf("fork: backend sampler, switch off: parent %d (alone %d), child %d (alone %d)\n", ok ? r[0].toks[0].tok : -1, solo_p.toks[0].tok,
                    ok ? r[1].toks[0].tok : -1, solo_c.toks[0].tok);
            check(ok && r[1].toks[0].tok == r[0].toks[0].tok && r[1].toks[0].tok != solo_c.toks[0].tok,
                    "fork: without --sched-invariant the child gets the token of the backend sampler of the parent (the old rule, unchanged)");
        }
    }

    // under the switch, without a backend sampler, the child samples with its own seed: two seeds whose first tokens differ alone
    {
        common_params p_on = params;
        p_on.sched_invariant = true;

        const json data = { { "n_predict", 1 }, { "temperature", 1.0 }, { "n_probs", 2 }, { "post_sampling_probs", true }, { "cache_prompt", false },
                            { "stream", true } };

        test_server::stream_result solo_p;
        test_server::stream_result solo_c;
        const uint32_t seed = two_seeds(p_on, data, solo_p, solo_c);
        check(seed != 0, "fork: the switch, no backend sampler: two seeds give different first tokens for the prompt alone");
        if (seed == 0) {
            return;
        }

        std::vector<test_server::stream_result> r(2);
        const bool ok = fork_pair(p_on, data, seed, r);
        printf("fork: no backend sampler, the switch: parent %d (alone %d), child %d (alone %d)\n", ok ? r[0].toks[0].tok : -1, solo_p.toks[0].tok,
                ok ? r[1].toks[0].tok : -1, solo_c.toks[0].tok);
        check(ok && r[0].toks[0].tok == solo_p.toks[0].tok && r[1].toks[0].tok == solo_c.toks[0].tok,
                "fork: the switch, no backend sampler: the parent and the child sample their own tokens (seed, seed + 1)");
    }
}

// o5: the breaks of the prompt of B (slot 0, from position 0 in every arm) are its own. ub 16, batch 32, --checkpoint-keep-system.
//   shared prefix: min step 1, 120 tokens, user messages at 10 and 22 and the last one at 60; the idle slot 1 shares exactly 85 tokens
//                  with the prompt of B, or none (the rule before: a break 64 tokens before the end of the shared prefix, at 21).
//   extra break:   min step 20, user messages at 10, 25, 40 and the last one at 70; --checkpoint-offsets 94,20,4 adds a break and a
//                  checkpoint at 26 to those of the default offsets (n - 4 - n_ubatch, n - 4). The user message at 40 breaks in both
//                  arms, 40 - 10 > 20 (the rule before spaced the user message breaks from the last checkpoint of the slot: 26 in the
//                  arm with the extra break, and 40 - 26 <= 20 did not break).
// Each pair: the same start, the same target and draft ubatches, the same tokens and probabilities; an empty list never counts as equal.
struct o5_run {
    bool ok = false;
    test_server::stream_result rb;
    seq_view tgt;
    seq_view dft;
    slot_file sf; // of slot 0 after B
};

static const std::vector<common_chat_msg_span> o5_spans_a = {
    { COMMON_CHAT_ROLE_SYSTEM, 0, 10 }, { COMMON_CHAT_ROLE_USER, 10, 12 }, { COMMON_CHAT_ROLE_USER, 22, 18 },
    { COMMON_CHAT_ROLE_ASSISTANT, 40, 20 }, { COMMON_CHAT_ROLE_USER, 60, 60 },
};

static const std::vector<common_chat_msg_span> o5_spans_b = {
    { COMMON_CHAT_ROLE_SYSTEM, 0, 10 }, { COMMON_CHAT_ROLE_USER, 10, 15 }, { COMMON_CHAT_ROLE_USER, 25, 15 },
    { COMMON_CHAT_ROLE_USER, 40, 15 }, { COMMON_CHAT_ROLE_ASSISTANT, 55, 15 }, { COMMON_CHAT_ROLE_USER, 70, 50 },
};

static const json o5_data = { { "n_predict", 4 }, { "temperature", 0.6 }, { "seed", 71 }, { "n_probs", 4 }, { "cache_prompt", true },
                              { "ignore_eos", true }, { "stream", true } };

// B: 120 tokens made with seed_b; share >= 0: the idle slot 1 first holds a prompt of 100 tokens that shares exactly share tokens with B
static o5_run run_o5_b(const common_params & params, int share, int seed_b, const std::vector<common_chat_msg_span> & spans, const char * name) {
    o5_run res;
    test_server srv;
    if (!srv.start(params)) {
        return res;
    }
    const int n_vocab = llama_vocab_n_tokens(srv.vocab);

    const llama_tokens pb = make_tokens(120, seed_b, n_vocab);
    bool ok_a = true;
    if (share >= 0) {
        llama_tokens pa = make_tokens(100, 82, n_vocab);
        std::copy(pb.begin(), pb.begin() + share, pa.begin());
        auto rda = srv.post(1, pa, data_prompt);
        ok_a = test_server::wait(*rda).ok;
    }

    take_ubatches();
    auto rdb = srv.post(0, pb, o5_data, spans);
    test_server::read_stream(*rdb, res.rb);
    std::string path = case_file(std::string(name) + ".slot");
    for (char & c : path) {
        c = c == ' ' || c == ':' ? '-' : c;
    }
    const bool saved = srv.save_slot(0, path);
    srv.stop();
    const auto ubs = take_ubatches(name);

    res.ok  = ok_a && res.rb.ok && saved;
    res.tgt = view_of(ubs, 0, (int) pb.size(), false);
    res.dft = view_of(ubs, 0, (int) pb.size(), true);
    res.sf  = read_slot_file(path);
    return res;
}

static bool has_cut(const std::vector<std::pair<llama_pos, int>> & segs, llama_pos pos) {
    for (const auto & seg : segs) {
        if (seg.first == pos) {
            return true;
        }
    }
    return false;
}

// two arms of B from position 0: the same target and draft ubatches (none empty) and the same 4 tokens with 4 probabilities each
static void check_o5_pair(const char * what, const o5_run & x, const o5_run & y) {
    printf("o5: %s: arm 1: target%s, draft%s\n", what, segs_str(x.tgt.segs).c_str(), segs_str(x.dft.segs).c_str());
    printf("o5: %s: arm 2: target%s, draft%s\n", what, segs_str(y.tgt.segs).c_str(), segs_str(y.dft.segs).c_str());
    const bool both = !x.tgt.segs.empty() && !x.dft.segs.empty() && !y.tgt.segs.empty() && !y.dft.segs.empty();
    check(x.ok && y.ok && both, string_format("o5: %s: both arms complete, with target and draft ubatches of B", what));
    check(both && x.rb.n_cache == 0 && y.rb.n_cache == 0 && x.tgt.segs[0].first == 0 && y.tgt.segs[0].first == 0 && x.dft.segs[0].first == 0 &&
            y.dft.segs[0].first == 0, string_format("o5: %s: B starts at position 0 in both arms", what));
    check(both && x.tgt.segs == y.tgt.segs && x.dft.segs == y.dft.segs, string_format("o5: %s: the target and draft ubatches of B are the same in both arms", what));
    bool probs = x.rb.toks.size() == 4 && y.rb.toks.size() == 4;
    for (const auto * r : { &x.rb, &y.rb }) {
        for (const auto & t : r->toks) {
            probs = probs && t.probs.size() == 4;
        }
    }
    const int d = first_diff(x.rb, y.rb);
    check(probs && d < 0, string_format("o5: %s: B sends 4 tokens with 4 probabilities each, the same in both arms (first diff %d)", what, d));
}

static void run_o5(const common_params & params_in) {
    common_params params = base_params(params_in);
    params.checkpoint_keep_system = true;
    params.checkpoint_min_step    = 1;

    {
        const auto r85 = run_o5_b(params, 85, 81, o5_spans_a, "o5: slot 1 shares 85 tokens");
        const auto r0  = run_o5_b(params, 0,  81, o5_spans_a, "o5: slot 1 shares no token");
        check_o5_pair("shared prefix", r85, r0);
        check(!has_cut(r85.tgt.segs, 21) && !has_cut(r0.tgt.segs, 21) && has_cut(r85.tgt.segs, 22) && has_cut(r0.tgt.segs, 22),
                "o5: shared prefix: no break at 21 (64 tokens before the end of the shared prefix), the user message at 22 breaks, in both arms");
    }

    params.checkpoint_min_step = 20;
    {
        common_params p = params;
        p.checkpoint_offsets = { 94, 20, 4 };
        const auto rx = run_o5_b(p,      -1, 83, o5_spans_b, "o5: extra break at 26");
        const auto ry = run_o5_b(params, -1, 83, o5_spans_b, "o5: default offsets");
        check_o5_pair("extra break", rx, ry);

        const auto ck_x = rx.sf.ckpt_n_tokens();
        const auto ck_y = ry.sf.ckpt_n_tokens();
        std::string sx, sy;
        for (const int64_t c : ck_x) { sx += string_format(" %d", (int) c); }
        for (const int64_t c : ck_y) { sy += string_format(" %d", (int) c); }
        printf("o5: extra break: checkpoints of B: arm 1%s, arm 2%s\n", sx.c_str(), sy.c_str());
        const bool x26 = rx.sf.ok && std::find(ck_x.begin(), ck_x.end(), 26) != ck_x.end();
        const bool y26 = ry.sf.ok && std::find(ck_y.begin(), ck_y.end(), 26) != ck_y.end();
        check(x26 && ry.sf.ok && !y26, "o5: extra break: the arm with --checkpoint-offsets 94,20,4 made a checkpoint at 26, the other one not");
        bool user = true;
        for (const llama_pos pos : { 10, 40, 70 }) {
            user = user && has_cut(rx.tgt.segs, pos) && has_cut(ry.tgt.segs, pos) && has_cut(rx.dft.segs, pos) && has_cut(ry.dft.segs, pos);
        }
        check(user, "o5: extra break: the user messages at 10, 40 and 70 start target and draft ubatches in both arms");

        // An earlier server used ubatch 16. The first default break of this server must follow its own ubatch.
        p.checkpoint_offsets.clear();
        p.n_ubatch = 24;
        const auto rz = run_o5_b(p, -1, 83, o5_spans_b, "o5: changed ubatch");
        const int cut = 120 - 4 - p.n_ubatch;
        check(rz.ok && has_cut(rz.tgt.segs, cut) && has_cut(rz.dft.segs, cut),
                string_format("o5: changed ubatch: target%s and draft%s break at %d", segs_str(rz.tgt.segs).c_str(), segs_str(rz.dft.segs).c_str(), cut));
    }
}

// fail-gen: B (slot 0) generates with drafts, the prompt of C2 (slot 1) arrives; the generated call of B in the next step, after its
// drafts were sampled, is aborted: B fails with its tokens sent once each, no later row of B is decoded, its state is empty, the prompt of
// C2 is the next call and C2 sends the tokens of the run without B
static void run_fail_gen(const common_params & params_in) {
    common_params params = base_params(params_in);
    params.n_batch = 64;

    const json data_b  = { { "n_predict", 48 }, { "temperature", 0.6 }, { "seed", 91 }, { "n_probs", 2 }, { "cache_prompt", false },
                           { "ignore_eos", true }, { "stream", true } };
    const json data_c2 = { { "n_predict", 8 },  { "temperature", 1.0 }, { "seed", 22 }, { "n_probs", 2 }, { "cache_prompt", false },
                           { "ignore_eos", true }, { "stream", true } };

    auto run = [&](bool with_b, const char * name, std::vector<ub_rec> & recs, test_server::stream_result & rb, test_server::stream_result & rc2,
            llama_pos & pos_max_tgt, llama_pos & pos_max_dft, int & n_fired) {
        set_fault(false, -1, 0);

        test_server srv;
        if (!srv.start(params, set_abort_callbacks)) {
            return false;
        }
        const int n_vocab = llama_vocab_n_tokens(srv.vocab);
        llama_context * ctx_tgt = srv.ctx.get_llama_context();
        llama_context * ctx_dft = srv.ctx.get_llama_context_dft();
        take_ubatches();

        std::unique_ptr<server_response_reader> rdb;
        bool held = true;
        if (with_b) {
            set_hold_at(0, 24);
            rdb = srv.post(0, make_tokens(20, 92, n_vocab), data_b);
            held = wait_holding();
        }
        auto rdc = srv.post(1, make_tokens(50, 22, n_vocab), data_c2);
        if (with_b) {
            // the next target call of B: the generated call of the next step, before the prompt of C2 in the same batch
            set_fault(false, 0, 0, true);
            set_hold_at(-1, 0);
            test_server::read_stream(*rdb, rb);
        }
        test_server::read_stream(*rdc, rc2);

        // the loop thread is joined before the records and the states are read
        srv.stop();
        recs    = take_ubatches(name, true);
        n_fired = g_n_fired;
        pos_max_tgt = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), 0);
        pos_max_dft = ctx_dft ? llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) : -2;

        set_fault(false, -1, 0);
        set_hold_at(-1, 0);
        return held;
    };

    std::vector<ub_rec> recs_ref;
    std::vector<ub_rec> recs;
    test_server::stream_result rb_ref, rc_ref, rb, rc;
    llama_pos pm_t = -2, pm_d = -2, pm_t_ref = -2, pm_d_ref = -2;
    int n_fired_ref = 0;
    int n_fired     = 0;
    const bool ok_ref = run(false, "fail-gen: C2 alone", recs_ref, rb_ref, rc_ref, pm_t_ref, pm_d_ref, n_fired_ref);
    const bool ok     = run(true,  "fail-gen: B fails in a generated call", recs, rb, rc, pm_t, pm_d, n_fired);

    printf("fail-gen: B %s after %zu tokens, C2 %s, B pos_max target %d draft %d\n", rb.ok ? "ok" : rb.err.c_str(), rb.toks.size(),
            rc.ok ? "ok" : rc.err.c_str(), pm_t, pm_d);
    check(ok_ref && ok, "fail-gen: the server contexts load the model and the server was held");
    check(n_fired == 1 && !rb.ok && rb.err == "Decode aborted.", "fail-gen: one call aborted, B fails with \"Decode aborted.\"");

    size_t k = recs.size();
    for (size_t i = 0; i < recs.size(); i++) {
        if (recs[i].fault) {
            k = i;
            break;
        }
    }
    bool other = false;
    const auto rows_b = k < recs.size() ? rows_of(recs[k], 0, &other) : std::make_pair((llama_pos) -1, 0);
    check(k < recs.size() && rows_b.first >= 20 && rows_b.second >= 2 && !other,
            string_format("fail-gen: the aborted call is a generated call of B with its drafts (%d rows at %d)", rows_b.second, rows_b.first));

    size_t j = k + 1;
    while (j < recs.size() && !recs[j].input) {
        j++;
    }
    int n_rows_b = 0;
    for (size_t i = j; i < recs.size(); i++) {
        n_rows_b += rows_of(recs[i], 0).second;
    }
    const size_t next = k < recs.size() ? next_target_call(recs, k) : recs.size();
    bool other_c2 = false;
    check(k < recs.size() && n_rows_b == 0, string_format("fail-gen: no target or draft row of B after the failed call (%d rows)", n_rows_b));
    check(next < recs.size() && rows_of(recs[next], 1, &other_c2).first == 0 && !other_c2, "fail-gen: the next target call is the prompt of C2");
    check(pm_t == -1 && pm_d == -1, "fail-gen: the state of B is empty in the target and in the draft");
    check(rb.toks.size() >= 1 && seq_numbers_ok(rb), "fail-gen: the tokens that B sent carry n_decoded 1, 2, 3, ... (none twice)");
    const int d = first_diff(rc, rc_ref);
    check(rc.ok && rc_ref.ok && seq_numbers_ok(rc) && d < 0, string_format("fail-gen: C2 sends the tokens and probabilities of the run without B (first diff %d)", d));
}

// fail-done: a failed call when the parent of the n_cmpl group has already finished. B (n_cmpl 2: the parent in slot 0, the child in
// slot 1, 32 tokens each) has a stop string that only the parent meets, after at most 4 tokens; the child goes on. The server is held in a
// target call of the child after the parent ended; U (another request) is then posted to slot 0, the slot of the parent, and the next
// target call of the child is aborted: the prompt of U is decoded in calls of its own in the same outer batch. The tasks by their id:
// the parent keeps its one final result and gets no error, the child gets one error and nothing more, U completes. With a KV stream per
// slot U sends the tokens and probabilities of U in a server that ran the same B without the fault before it.
struct fdone_task {
    int         id       = -1;
    int         n_tokens = 0; // of partial results
    int         n_final  = 0;
    int         n_err    = 0;
    std::string err;
    stop_type   stop     = STOP_TYPE_NONE;
    llama_tokens toks;
};

struct fdone_run {
    bool started = false;
    bool held    = false;
    int  n_fired = 0;
    int  n_extra = 0;  // results for the tasks of B after each had its terminal result
    bool parent_done_at_post = false; // the parent had its one final result at its stop string when U was posted and the fault armed

    fdone_task parent;
    fdone_task child;
    int        id_u = -1;
    test_server::stream_result ru;

    std::vector<std::string> trace;
};

static llama_tokens fdone_prompt(int n_vocab) {
    return make_tokens(10, 141, n_vocab);
}

// stop: the stop string of B (empty: none); fault: hold and abort a call of the child (else U is posted when B has ended)
static fdone_run run_fail_done_case(const common_params & params, const std::string & stop, bool fault, const char * name) {
    fdone_run res;

    std::string trace_name = name;
    for (char & c : trace_name) {
        c = c == ' ' || c == ':' || c == ',' ? '-' : c;
    }
    server_trace trace(trace_name);
    test_server srv;
    if (!srv.start(params, set_abort_callbacks)) {
        trace.finish();
        return res;
    }
    res.started = true;
    const int n_vocab = llama_vocab_n_tokens(srv.vocab);

    json data_b = { { "n_predict", 32 }, { "temperature", 1.0 }, { "seed", 51 }, { "n_probs", 2 }, { "cache_prompt", false },
                    { "ignore_eos", true }, { "stream", true }, { "n_cmpl", 2 } };
    if (!stop.empty()) {
        data_b["stop"] = json::array({ stop });
    }
    const json data_u = { { "n_predict", 6 }, { "temperature", 0.6 }, { "seed", 61 }, { "n_probs", 2 }, { "cache_prompt", false },
                          { "ignore_eos", true }, { "stream", true } };

    // hold the server in the target call of the child that reaches its token 24: the parent stops after at most 4 tokens, and each
    // step gives each generating task at least one token
    if (fault) {
        set_hold_at(1, 10 + 24);
    }
    take_ubatches();
    auto rd = std::move(srv.post_together({ { 0, fdone_prompt(n_vocab), data_b } }).front());
    std::vector<int> ids(rd->id_tasks.begin(), rd->id_tasks.end());
    std::sort(ids.begin(), ids.end());
    res.parent.id = ids.size() == 2 ? ids[0] : -1;
    res.child.id  = ids.size() == 2 ? ids[1] : -1;

    // the results of the tasks of B, without the reader (it stops at the first error and cancels the other task)
    auto recv = [&](int timeout_s) {
        auto out = rd->queue_results.recv_with_timeout(rd->id_tasks, timeout_s);
        if (!out) {
            return false;
        }
        fdone_task & t = out->id == res.parent.id ? res.parent : res.child;
        if (t.n_final + t.n_err > 0) {
            res.n_extra++;
        }
        if (out->is_error()) {
            auto * e = dynamic_cast<server_task_result_error *>(out.get());
            t.n_err++;
            t.err = e ? e->err_msg : "error";
        } else if (auto * part = dynamic_cast<server_task_result_cmpl_partial *>(out.get())) {
            t.n_tokens += (int) part->tokens.size();
            t.toks.insert(t.toks.end(), part->tokens.begin(), part->tokens.end());
        } else if (auto * fin = dynamic_cast<server_task_result_cmpl_final *>(out.get())) {
            t.n_final++;
            t.stop = fin->stop;
        }
        return true;
    };

    std::unique_ptr<server_response_reader> rd_u;
    if (fault) {
        // the parent ends before the server holds in the call of the child
        res.held = wait_holding();
        while (res.parent.n_final + res.parent.n_err == 0 && recv(2)) {
        }
        res.parent_done_at_post = res.held && res.parent.n_final == 1 && res.parent.n_err == 0 && res.parent.stop == STOP_TYPE_WORD;
        rd_u = srv.post(0, make_tokens(30, 142, n_vocab), data_u);
        // the next target call of the child is aborted
        set_fault(false, 1, 10 + 25, true);
        set_hold_at(-1, 0);
    }
    while ((res.parent.n_final + res.parent.n_err == 0 || res.child.n_final + res.child.n_err == 0) && recv(2)) {
    }
    // anything more for B within 1 s is counted in n_extra
    while (recv(1)) {
    }
    if (!fault) {
        rd_u = srv.post(0, make_tokens(30, 142, n_vocab), data_u);
    }
    res.id_u = *rd_u->id_tasks.begin();
    test_server::read_stream(*rd_u, res.ru);

    srv.stop();
    res.trace   = trace.finish();
    take_ubatches(name);
    res.n_fired = g_n_fired;
    set_fault(false, -1, 0);
    set_hold_at(-1, 0);
    return res;
}

static void run_fail_done(const common_params & params_in) {
    common_params base = base_params(params_in);
    base.n_parallel = 2;
    base.n_ctx      = 512;

    // the texts of the parent and of the child without a stop string, then a stop string of a few tokens of the parent that the text of
    // the child does not hold
    std::string stop;
    int k_stop = -1;
    {
        const auto r0 = run_fail_done_case(base, "", false, "fail-done: B without a stop string");
        check(r0.started && r0.parent.n_final == 1 && r0.child.n_final == 1 && r0.parent.n_tokens == 32 && r0.child.n_tokens == 32,
                "fail-done: without a stop string, the parent and the child of B send 32 tokens each");
        if (r0.parent.toks.size() == 32) {
            test_server srv0;
            if (srv0.start(base)) {
                auto piece = [&](llama_token t) {
                    char buf[256];
                    const int n = llama_token_to_piece(srv0.vocab, t, buf, sizeof(buf), 0, true);
                    return std::string(buf, std::max(0, n));
                };
                std::string text_c;
                for (const llama_token t : r0.child.toks) {
                    text_c += piece(t);
                }
                for (int k = 2; k <= 4 && stop.empty(); k++) {
                    for (int w = 1; w <= k && stop.empty(); w++) {
                        std::string s;
                        std::string before;
                        for (int i = 0; i < k; i++) {
                            (i < k - w ? before : s) += piece(r0.parent.toks[i]);
                        }
                        std::string text_p = before + s;
                        if (s.size() >= 4 && text_p.find(s) == before.size() && text_c.find(s) == std::string::npos) {
                            stop   = s;
                            k_stop = k;
                        }
                    }
                }
                auto rd = srv0.post(0, make_tokens(4, 140, llama_vocab_n_tokens(srv0.vocab)), data_prompt);
                test_server::wait(*rd);
                srv0.stop();
            }
        }
        check(!stop.empty(), string_format("fail-done: a stop string of the parent that the child does not send (the first %d tokens of the parent)", k_stop));
        if (stop.empty()) {
            return;
        }
    }

    for (const bool unified : { false, true }) {
        common_params p = base;
        p.kv_unified = unified;
        const char * lay = unified ? "unified KV" : "a KV stream per slot";

        const auto r   = run_fail_done_case(p, stop, true,  string_format("fail-done: %s", lay).c_str());
        const auto ref = run_fail_done_case(p, stop, false, string_format("fail-done: %s, without the fault", lay).c_str());

        printf("fail-done: %s: parent task %d: %d tokens, %d finals (stop %d), %d errors; child task %d: %d tokens, %d finals, %d errors (%s); "
                "results after the end %d; U %s, %zu tokens\n", lay, r.parent.id, r.parent.n_tokens, r.parent.n_final, (int) r.parent.stop,
                r.parent.n_err, r.child.id, r.child.n_tokens, r.child.n_final, r.child.n_err, r.child.err.c_str(), r.n_extra,
                r.ru.ok ? "ok" : r.ru.err.c_str(), r.ru.toks.size());
        check(r.started && r.held && r.n_fired == 1, string_format("fail-done: %s: the server was held in a call of the child and the fault stopped one call (%d)", lay, r.n_fired));
        check(r.parent.n_final == 1 && r.parent.n_err == 0 && r.parent.stop == STOP_TYPE_WORD && r.parent.n_tokens == k_stop,
                string_format("fail-done: %s: the parent ended at its stop string after %d tokens with one final result and no error", lay, k_stop));
        check(ref.parent.n_final == 1 && ref.parent.n_err == 0 && ref.parent.toks == r.parent.toks && ref.child.n_final == 1 && ref.child.n_tokens == 32,
                string_format("fail-done: %s: without the fault the parent sends the same tokens and the child all 32", lay));
        check(r.child.n_err == 1 && r.child.err == "Decode aborted." && r.child.n_final == 0 && r.child.n_tokens < 32 && r.n_extra == 0,
                string_format("fail-done: %s: the child gets one error \"Decode aborted.\", no final result, nothing for the tasks of B after their end (%d)", lay, r.n_extra));
        check(trace_task_lines(r.trace, r.child.id, "this request fails with the other requests of its decode call") == 1 &&
                trace_task_lines(r.trace, r.parent.id, "this request fails") == 0,
                string_format("fail-done: %s: one failure line of the server for the child, none for the parent", lay));

        check(r.parent_done_at_post, string_format("fail-done: %s: the parent had its one final result at its stop string when U was posted and the fault was armed", lay));

        // the failed call: the decode call before the one "Decode aborted." line of the server; it holds only generated rows of the child,
        // U was launched before it and is not in it, calls of only prompt rows of U follow in the same outer batch, no row of the child later
        size_t i_err = r.trace.size();
        int n_abort = 0;
        for (size_t i = 0; i < r.trace.size(); i++) {
            if (r.trace[i].find("Decode aborted. off = ") != std::string::npos) {
                n_abort++;
                i_err = std::min(i_err, i);
            }
        }
        const auto calls = trace_calls(r.trace);
        int k_fail = -1;
        for (int k = 0; k < (int) calls.size(); k++) {
            if (calls[k].line < i_err) {
                k_fail = k;
            }
        }
        bool launched = false;
        for (size_t i = 0; k_fail >= 0 && i < calls[k_fail].line; i++) {
            launched = launched || r.trace[i].find(string_format("| task %d | processing task", r.id_u)) != std::string::npos;
        }
        const bool alone = k_fail >= 0 && calls[k_fail].runs == string_format(" 1:%dg", calls[k_fail].n);
        int  n_u_after   = 0;
        bool other_after = false;
        bool child_after = false;
        for (int k = k_fail + 1; k_fail >= 0 && k < (int) calls.size(); k++) {
            const bool u_prompt = calls[k].runs == string_format(" 0:%dp", calls[k].n);
            if (calls[k].batch == calls[k_fail].batch) {
                n_u_after   += u_prompt ? 1 : 0;
                other_after  = other_after || !u_prompt;
            }
            child_after = child_after || calls[k].runs.find(" 1:") != std::string::npos;
        }
        check(n_abort == 1 && k_fail >= 0 && alone && launched && n_u_after >= 1 && !other_after && !child_after,
                string_format("fail-done: %s: the failed call (\"%s\") holds only generated rows of the child, U was launched before it, %d calls of only prompt rows of U "
                    "follow in its outer batch, no row of the child later (%d abort lines)", lay, k_fail >= 0 ? calls[k_fail].runs.c_str() : "", n_u_after, n_abort));
        check(r.ru.ok && r.ru.toks.size() == 6 && seq_numbers_ok(r.ru) && trace_task_lines(r.trace, r.id_u, "this request fails") == 0,
                string_format("fail-done: %s: U, in the slot of the finished parent, completes with its 6 tokens and no failure line", lay));
        if (!unified) {
            const int d = first_diff(r.ru, ref.ru);
            check(ref.ru.ok && d < 0, string_format("fail-done: %s: U sends the tokens and probabilities of U after B without the fault (first diff %d)", lay, d));
        }
    }
}

//
// reuse and restore: requests in order on one server
//

struct seq_req {
    int          id_slot = -1;
    llama_tokens prompt;
    json         data;
    int          erase   = -1; // SLOT_ERASE of this slot before the request
};

// a state that the slot selection of --slot-select-reuse ranked for a request (server trace): in an idle slot or in the prompt cache,
// its tokens, the prefix that it shares with the prompt and the tokens that the prompt can reuse
struct reuse_cand {
    bool in_cache = false;
    int  n_tokens = 0;
    int  n_prefix = 0;
    int  n_reuse  = 0;
};

struct seq_run {
    bool started = false;

    std::vector<test_server::stream_result> res; // per request

    // the last request: the states ranked for it, its selection line and the line of the load from the prompt cache (empty if none),
    // the sequence (slot) of its prompt rows and their target and draft ubatches
    std::vector<reuse_cand> cands;
    std::string             selected;
    std::string             loaded;
    int                     seq = -1;
    seq_view                tgt;
    seq_view                dft;

    int         n_restored = -2; // tokens of the SLOT_RESTORE before the requests, -1 on an error
    std::string err_restore;
    slot_file   sf;              // the slot file of slot `save` after the requests
    std::string slot_path;       // its path

    slot_file   sf_start;        // the slot of request `capture` when its prompt started (set_prompt_start_hook), before its first decode
    std::string start_path;      // its path
    int         start_slot = -1; // that slot
};

// restore: a SLOT_RESTORE of slot 0 from that file before the requests; save >= 0: SLOT_SAVE of that slot after them; capture >= 0: the
// slot of that request is saved when its prompt starts (the requests run one after the other: the n-th prompt start is request n)
static seq_run run_seq(const common_params & params, const std::vector<seq_req> & reqs, const char * name, const std::string & restore = "", int save = -1,
        int capture = -1) {
    seq_run res;

    std::string trace_name = name;
    for (char & c : trace_name) {
        c = c == ' ' || c == ':' || c == ',' ? '-' : c;
    }
    const std::string start_path = case_file(trace_name + ".start.slot");
    std::remove(start_path.c_str());
    int n_start = 0;
    int start_slot = -1;
    // the hook runs on the server thread; n_start and start_slot are read after stop()
    auto hook = [&](server_context & ctx) {
        ctx.set_prompt_start_hook([&, capture](int id_slot, int /*id_task*/) {
            if (n_start++ != capture) {
                return std::string();
            }
            start_slot = id_slot;
            return start_path;
        });
    };
    server_trace trace(trace_name);
    test_server srv;
    if (!srv.start(params, capture >= 0 ? std::function<void(server_context &)>(hook) : nullptr)) {
        trace.finish();
        return res;
    }
    res.started = true;

    if (!restore.empty()) {
        res.n_restored = srv.restore_slot(0, restore, res.err_restore);
    }
    for (size_t i = 0; i < reqs.size(); i++) {
        if (reqs[i].erase >= 0 && !srv.erase_slot(reqs[i].erase)) {
            res.started = false;
        }
        take_ubatches();
        auto rd = srv.post(reqs[i].id_slot, reqs[i].prompt, reqs[i].data);
        res.res.emplace_back();
        test_server::read_stream(*rd, res.res.back());
        srv.note_end(res.res.back());
    }
    const auto ubs = take_ubatches(name);
    if (save >= 0) {
        const std::string path = case_file(trace_name + ".slot");
        res.sf = srv.save_slot(save, path) ? read_slot_file(path) : slot_file();
        res.slot_path = res.sf.ok ? path : "";
    }
    srv.stop();
    const auto lines = trace.finish();
    if (capture >= 0) {
        res.start_slot = start_slot;
        res.sf_start   = read_slot_file(start_path);
        res.start_path = res.sf_start.ok ? start_path : "";
    }

    // the prompt rows of the last request: the one sequence with rows below its prompt length
    const int n_prompt = reqs.empty() ? 0 : (int) reqs.back().prompt.size();
    for (int sq = 0; sq < params.n_parallel; sq++) {
        if (!view_of(ubs, sq, n_prompt, false).segs.empty()) {
            res.seq = res.seq < 0 ? sq : -3; // -3: more than one
        }
    }
    if (res.seq >= 0) {
        res.tgt = view_of(ubs, res.seq, n_prompt, false);
        res.dft = view_of(ubs, res.seq, n_prompt, true);
    }

    // the selection of the last request: the states ranked after the selection line of the request before it
    std::vector<size_t> sel;
    for (size_t i = 0; i < lines.size(); i++) {
        if (lines[i].find("selected slot by reuse") != std::string::npos || lines[i].find("selected slot without reuse") != std::string::npos) {
            sel.push_back(i);
        }
    }
    if (sel.size() == reqs.size() && !sel.empty()) {
        const size_t i0 = sel.size() > 1 ? sel[sel.size() - 2] + 1 : 0;
        for (size_t i = i0; i < sel.back(); i++) {
            for (const char * key : { " - slot with ", " - cached prompt with " }) {
                const size_t p = lines[i].find(key);
                reuse_cand c;
                size_t n_ckpt = 0;
                size_t n_prefix = 0;
                if (p != std::string::npos &&
                        sscanf(lines[i].c_str() + p + strlen(key), "%d tokens, %zu checkpoints: common prefix %zu, reusable %d", &c.n_tokens, &n_ckpt, &n_prefix, &c.n_reuse) == 4) {
                    c.in_cache = key[3] == 'c';
                    c.n_prefix = (int) n_prefix;
                    res.cands.push_back(c);
                }
            }
        }
        res.selected = lines[sel.back()];
        for (size_t i = sel.back(); i < lines.size() && res.loaded.empty(); i++) {
            if (lines[i].find("loaded cached prompt into slot") != std::string::npos) {
                res.loaded = lines[i];
            }
        }
    }
    return res;
}

static void run_o5_endpoint(const common_params & params_in) {
    common_params p = base_params(params_in);
    p.checkpoint_offsets = { 32, 0 };
    p.n_ctx_checkpoints = 2;
    const auto original = run_o5_b(p, -1, 83, {}, "o5-grid");
    const bool saved = original.ok && original.sf.ok && original.sf.tokens.size() > 120 &&
            original.sf.ckpt_n_tokens() == std::vector<int64_t>({ 88, 120 });
    check(saved, "o5: offset zero stores the final prompt before generation");
    if (!saved) {
        return;
    }

    llama_tokens prompt(original.sf.tokens.begin(), original.sf.tokens.begin() + 120);
    for (bool append : { false, true }) {
        if (append) {
            // Diverge at the first generated token, so only the original prompt is reusable.
            prompt.push_back(original.sf.tokens[120] == 4 ? 5 : 4);
        }
        const int expected = append ? 120 : 88;
        const auto r = run_seq(p, { { 0, prompt, o5_data } }, append ? "o5-append" : "o5-repeat", case_file("o5-grid.slot"), -1, 0);
        check(r.started && r.n_restored > 120 && r.sf_start.ok && r.res.size() == 1 && r.res[0].ok && r.res[0].n_cache == expected &&
                !r.tgt.segs.empty() && r.tgt.segs.front().first == expected && !r.dft.segs.empty() && r.dft.segs.front().first == expected,
                append ? "o5: append resumes at the prompt endpoint" : "o5: repeat replays from the preceding checkpoint");
    }
}

static void run_o5_ladder(const common_params & params_in) {
    const auto p = ladder_params(params_in);
    const auto original = run_o5_b(p, -1, 83, {}, "o5-ladder");
    const bool saved = original.ok && original.sf.ok && original.sf.tokens.size() > 120 &&
            original.sf.ckpt_n_tokens() == std::vector<int64_t>({ 32, 64, 96, 112, 120 });
    check(saved, "o5: save the full blocks and the two tail steps before generation");
    if (!saved) {
        return;
    }

    llama_tokens prompt(original.sf.tokens.begin(), original.sf.tokens.begin() + 120);
    auto resume = [&](const char * name, int expected) {
        auto r = run_seq(p, { { 0, prompt, o5_data } }, name, case_file("o5-ladder.slot"), 0, 0);
        check(r.started && r.n_restored > 120 && r.sf_start.ok && (int) r.sf_start.tokens.size() == expected &&
                r.res.size() == 1 && r.res[0].ok && r.res[0].n_cache == expected && !r.tgt.segs.empty() && !r.dft.segs.empty() &&
                r.tgt.segs.front().first == expected && r.dft.segs.front().first == expected, name);
        return r.sf;
    };
    resume("o5-ladder-repeat", 112);
    prompt.push_back(original.sf.tokens[120] == 4 ? 5 : 4);
    resume("o5-ladder-append", 120);

    // The new grid includes 104, but the old prompt has no checkpoint there.
    prompt.resize(110);
    prompt[104] = prompt[104] == 4 ? 5 : 4;
    const auto revised = resume("o5-ladder-edit", 96);
    check(revised.ok && revised.ckpt_n_tokens() == std::vector<int64_t>({ 32, 64, 96, 104, 108 }),
            "o5: replace stale steps and do not save the final two tokens");
}

static std::string cands_str(const std::vector<reuse_cand> & cands) {
    std::string res;
    for (const auto & c : cands) {
        res += string_format(" [%s, %d tokens, prefix %d, reusable %d]", c.in_cache ? "cache" : "slot", c.n_tokens, c.n_prefix, c.n_reuse);
    }
    return res;
}

//
// references in a process of their own: the test runs itself again (its own executable, the same arguments) with
// LLAMA_TEST_SCHED_REF=<id> and LLAMA_TEST_SCHED_REF_OUT=<file>; that process computes only the reference <id> (run_ref_child()),
// writes the result of its last request and the path of the slot file of slot 0 to <file> and exits with 0 only when every request
// completed, the requested save worked and <file> was written; its output goes to <file>.log. Each call has its own <file>.
//

static std::vector<std::string> g_argv;
static std::string              g_self; // the path of this executable

// the cases that run this test again in a process of their own (posix_spawn); without it they are not supported on the platform and
// are not run (Linux runs them always)
static const std::vector<std::string> ref_cases = { "reuse", "restore", "restore-xslot" };
#if defined(_WIN32)
static const bool ref_supported = false;
#else
static const bool ref_supported = true;
#endif

// the path of this executable: /proc/self/exe on Linux, the loader on macOS, else argv[0] if it holds a '/' (a bare name was found in
// PATH, which may have changed); empty if unknown
static std::string self_path(const char * argv0) {
    std::string res;
#if defined(__linux__)
    GGML_UNUSED(argv0);
    char buf[PATH_MAX];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        res.assign(buf, n);
    }
#elif defined(__APPLE__)
    GGML_UNUSED(argv0);
    char buf[PATH_MAX];
    uint32_t size = sizeof(buf);
    char real[PATH_MAX];
    if (_NSGetExecutablePath(buf, &size) == 0 && realpath(buf, real) != nullptr) {
        res = real;
    }
#elif !defined(_WIN32)
    char real[PATH_MAX];
    if (argv0 != nullptr && strchr(argv0, '/') != nullptr && realpath(argv0, real) != nullptr) {
        res = real;
    }
#else
    GGML_UNUSED(argv0);
#endif
    return res;
}

#if !defined(_WIN32)
// creates an empty file that did not exist (O_EXCL): false if it exists or cannot be created
static bool create_new_file(const std::string & path) {
    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) {
        return false;
    }
    return close(fd) == 0;
}
#endif

struct ref_result {
    bool ok = false;
    std::string err;

    test_server::stream_result r;   // the last request
    std::vector<std::pair<llama_pos, int>> tgt;
    std::vector<std::pair<llama_pos, int>> dft;
    std::string selected;           // its selection line
    bool        loaded = false;     // the state came from the prompt cache
    std::string slot_path;          // the slot file of slot 0 after the requests (if saved)
    slot_file   sf;
    std::string start_path;         // the slot of the last request when its prompt started (if captured)
    slot_file   sf_start;
    int         start_slot = -1;
};

static std::string segs_out(const std::vector<std::pair<llama_pos, int>> & segs) {
    std::string res;
    for (const auto & [p0, n] : segs) {
        res += string_format(" %d:%d", p0, n);
    }
    return res;
}

static std::vector<std::pair<llama_pos, int>> segs_in(const std::string & s) {
    std::vector<std::pair<llama_pos, int>> res;
    size_t p = 0;
    while (p < s.size()) {
        int a = 0;
        int b = 0;
        if (sscanf(s.c_str() + p, " %d:%d", &a, &b) == 2) {
            res.push_back({ a, b });
        }
        const size_t q = s.find(' ', p + 1);
        p = q == std::string::npos ? s.size() : q;
    }
    return res;
}

// every request of the run completed
static bool all_completed(const seq_run & run, size_t n) {
    bool ok = run.started && run.res.size() == n;
    for (const auto & q : run.res) {
        ok = ok && q.ok;
    }
    return ok;
}

static bool write_ref(const std::string & path, const seq_run & run, size_t n_reqs, const std::string & slot_path, bool captured) {
    FILE * f = fopen(path.c_str(), "w");
    if (!f) {
        return false;
    }
    const bool ok = all_completed(run, n_reqs);
    fprintf(f, "ok %d\n", ok ? 1 : 0);
    if (ok) {
        const auto & r = run.res.back();
        fprintf(f, "n_cache %d\n", r.n_cache);
        fprintf(f, "tgt%s\n", segs_out(run.tgt.segs).c_str());
        fprintf(f, "dft%s\n", segs_out(run.dft.segs).c_str());
        fprintf(f, "loaded %d\n", run.loaded.empty() ? 0 : 1);
        fprintf(f, "slot %s\n", slot_path.c_str());
        if (captured) {
            fprintf(f, "start %d %s\n", run.start_slot, run.start_path.c_str());
        }
        for (const auto & t : r.toks) {
            fprintf(f, "tok %d %d %08x", t.n_decoded, t.tok, t.prob);
            for (const auto & [tok, prob] : t.probs) {
                fprintf(f, " %d:%08x", tok, prob);
            }
            fprintf(f, "\n");
        }
        fprintf(f, "selected %s", run.selected.empty() ? "\n" : run.selected.c_str());
    }
    const bool written = !ferror(f);
    return fclose(f) == 0 && written;
}

static ref_result read_ref(const std::string & path) {
    ref_result res;
    FILE * f = fopen(path.c_str(), "r");
    if (!f) {
        res.err = "no result file";
        return res;
    }
    char buf[8192];
    while (fgets(buf, sizeof(buf), f)) {
        std::string l = buf;
        if (!l.empty() && l.back() == '\n') {
            l.pop_back();
        }
        const std::string key = l.substr(0, l.find(' '));
        const std::string val = l.size() > key.size() ? l.substr(key.size() + 1) : "";
        if (key == "ok") {
            res.ok = val == "1";
            res.r.ok = res.ok;
        } else if (key == "n_cache") {
            res.r.n_cache = atoi(val.c_str());
        } else if (key == "tgt") {
            res.tgt = segs_in(val);
        } else if (key == "dft") {
            res.dft = segs_in(val);
        } else if (key == "loaded") {
            res.loaded = val == "1";
        } else if (key == "slot") {
            res.slot_path = val;
        } else if (key == "start") {
            char sp[4096] = {};
            if (sscanf(val.c_str(), "%d %4095s", &res.start_slot, sp) == 2) {
                res.start_path = sp;
            }
        } else if (key == "selected") {
            res.selected = val;
        } else if (key == "tok") {
            test_server::tok_rec t;
            int n = 0;
            if (sscanf(val.c_str(), "%d %d %x%n", &t.n_decoded, &t.tok, &t.prob, &n) == 3) {
                size_t p = n;
                while (p < val.size()) {
                    int tok = 0;
                    uint32_t prob = 0;
                    int m = 0;
                    if (sscanf(val.c_str() + p, " %d:%x%n", &tok, &prob, &m) != 2) {
                        break;
                    }
                    t.probs.push_back({ tok, prob });
                    p += m;
                }
                res.r.toks.push_back(t);
            }
        }
    }
    fclose(f);
    if (res.ok && !res.slot_path.empty()) {
        res.sf = read_slot_file(res.slot_path);
    }
    if (res.ok && !res.start_path.empty()) {
        res.sf_start = read_slot_file(res.start_path);
    }
    return res;
}

// runs the reference id in a process of its own and reads its result; err is set unless that process exited with 0
static ref_result run_ref(const std::string & id) {
    ref_result res;
#if defined(_WIN32)
    res.err = "no reference process on this platform";
    return res;
#else
    static int n_call = 0;
    std::string name = id;
    for (char & c : name) {
        c = c == ':' || c == ' ' ? '-' : c;
    }
    // the result file and its log are new files of this call: a file of another run is never read
    const std::string out = case_file(string_format("ref-%s-%d-%d.txt", name.c_str(), (int) getpid(), n_call++));
    if (!create_new_file(out)) {
        res.err = "the result file exists or cannot be created: " + out;
        return res;
    }

    std::vector<char *> argv;
    for (auto & a : g_argv) {
        argv.push_back(const_cast<char *>(a.c_str()));
    }
    argv.push_back(nullptr);

    std::vector<std::string> env_s;
    for (char ** e = environ; *e; e++) {
        if (strncmp(*e, "LLAMA_TEST_SCHED_REF", 20) != 0) {
            env_s.emplace_back(*e);
        }
    }
    env_s.push_back("LLAMA_TEST_SCHED_REF=" + id);
    env_s.push_back("LLAMA_TEST_SCHED_REF_OUT=" + out);
    if (sched_gpu()) {
        // the reference runs as this process: the same command line and the switches of the device run, its own log file
        const auto env_of = [](const char * name) { const char * v = getenv(name); return std::string(v ? v : "(unset)"); };
        printf("reference %s: the command line of this process (%zu arguments), LLAMA_TEST_SCHED_GPU=%s LLAMA_TEST_FLAG=%s LLAMA_ARG_SCHED_INVARIANT=%s "
                "GGML_KPERF_OFF=%s, log %s.log\n", id.c_str(), g_argv.size(), env_of("LLAMA_TEST_SCHED_GPU").c_str(), env_of("LLAMA_TEST_FLAG").c_str(),
                env_of("LLAMA_ARG_SCHED_INVARIANT").c_str(), env_of("GGML_KPERF_OFF").c_str(), out.c_str());
    }
    std::vector<char *> envp;
    for (auto & e : env_s) {
        envp.push_back(const_cast<char *>(e.c_str()));
    }
    envp.push_back(nullptr);

    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    const std::string log = out + ".log";
    posix_spawn_file_actions_addopen(&fa, 1, log.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
    posix_spawn_file_actions_adddup2(&fa, 1, 2);

    pid_t pid = 0;
    if (g_self.empty() || posix_spawn(&pid, g_self.c_str(), &fa, nullptr, argv.data(), envp.data()) != 0) {
        posix_spawn_file_actions_destroy(&fa);
        res.err = "spawn failed";
        return res;
    }
    posix_spawn_file_actions_destroy(&fa);
    int   status = -1;
    pid_t w      = -1;
    do {
        w = waitpid(pid, &status, 0);
    } while (w < 0 && errno == EINTR);
    if (w != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        res.err = string_format("reference process %d: waitpid %d, status %d", (int) pid, (int) w, status);
        return res;
    }
    res = read_ref(out);
    if (!res.ok) {
        res.err = "the reference process exited with 0 but its result is not ok: " + out;
    }
    printf("reference %s: process %d, exit 0, %s\n", id.c_str(), (int) pid, res.ok ? "ok" : res.err.c_str());
    return res;
#endif
}

//
// reuse
//

static common_params reuse_params(const common_params & params_in, bool unified) {
    common_params params = base_params(params_in);
    params.n_parallel             = 2;
    params.n_ctx                  = 512;
    // the prompt cache must hold the states these cases save: on a GPU model one state of ~80 tokens with its
    // checkpoints is ~190 MiB (64 MiB made the cache skip it, and nothing was restored); on the CPU it is < 1 MiB
    params.cache_ram_mib          = 1024;
    params.slot_select_reuse      = true;
    params.checkpoint_keep_system = true;
    params.checkpoint_system_end  = true;
    params.kv_unified             = unified;
    return params;
}

// the requests of reuse: B0 and B in conversation "b", X in "x", Z in "z", N in "n"; B2 is the prompt of X, its first token t1 and 39 more
struct reuse_fixture {
    llama_tokens pb;
    llama_tokens px;
    seq_req b0;
    seq_req x;
    seq_req z;
    seq_req n;
    seq_req b;

    reuse_fixture(int n_vocab) {
        pb = make_tokens(120, 121, n_vocab);
        const llama_tokens pb0(pb.begin(), pb.begin() + 21);
        px.assign(pb.begin(), pb.begin() + 60);
        for (const llama_token t : make_tokens(20, 122, n_vocab)) {
            px.push_back(t);
        }
        llama_tokens pn(pb.begin(), pb.begin() + 10);
        for (const llama_token t : make_tokens(30, 124, n_vocab)) {
            pn.push_back(t);
        }
        b0 = { 0,  pb0, data_of("b", 2, 0.0) };
        x  = { 1,  px,  data_of("x", 2, 0.0) };
        z  = { 1,  make_tokens(30, 123, n_vocab), data_of("z", 2, 0.0) };
        n  = { 0,  pn,  data_of("n", 2, 0.0) };
        b  = { -1, pb,  data_of("b", 4, 0.6) };
    }

    seq_req b2(llama_token t1, int n_vocab) const {
        llama_tokens p = px;
        p.push_back(t1);
        for (const llama_token t : make_tokens(39, 125, n_vocab)) {
            p.push_back(t);
        }
        return { -1, p, data_of("b", 4, 0.6) };
    }

    static json data_of(const char * key, int n_predict, double temp) {
        json d = { { "n_predict", n_predict }, { "temperature", temp }, { "cache_prompt", true }, { "ignore_eos", true }, { "stream", true },
                   { "prompt_cache_key", key } };
        if (temp > 0.0) {
            d["seed"]    = 101;
            d["n_probs"] = 4;
        }
        return d;
    }
};

//
// restore
//

// a copy of the model file fname with general.architecture = label, the string keys kv and the string arrays arr, the tensors as they
// are; false if it cannot be written (the tensor infos of a read context have no data, so the copy gets the tensors of the ggml context,
// default alignment only)
static bool relabel_arch(const std::string & fname, const std::string & out, const std::string & label,
        const std::vector<std::pair<std::string, std::string>> & kv = {},
        const std::vector<std::pair<std::string, std::vector<std::string>>> & arr = {}) {
    ggml_context * ctx = nullptr;
    gguf_context * src = gguf_init_from_file(fname.c_str(), { /*.no_alloc =*/ false, /*.ctx =*/ &ctx });
    if (!src) {
        return false;
    }
    bool ok = gguf_get_alignment(src) == GGUF_DEFAULT_ALIGNMENT;
    gguf_context * dst = gguf_init_empty();
    gguf_set_kv(dst, src);
    gguf_set_val_str(dst, "general.architecture", label.c_str());
    for (const auto & [key, val] : kv) {
        gguf_set_val_str(dst, key.c_str(), val.c_str());
    }
    for (const auto & [key, vals] : arr) {
        std::vector<const char *> data;
        for (const auto & v : vals) {
            data.push_back(v.c_str());
        }
        gguf_set_arr_str(dst, key.c_str(), data.data(), data.size());
    }
    for (int64_t i = 0; ok && i < gguf_get_n_tensors(src); ++i) {
        const ggml_tensor * t = ggml_get_tensor(ctx, gguf_get_tensor_name(src, i));
        ok = t != nullptr;
        if (ok) {
            gguf_add_tensor(dst, t);
        }
    }
    ok = ok && gguf_write_to_file(dst, out.c_str(), false);
    gguf_free(dst);
    gguf_free(src);
    ggml_free(ctx);
    return ok;
}

// --override-kv general.architecture=str:<arch>, with the empty last entry that common_model_params_to_llama() wants
static void override_arch(common_params & params, const std::string & arch) {
    llama_model_kv_override o = {};
    o.tag = LLAMA_KV_OVERRIDE_TYPE_STR;
    snprintf(o.key, sizeof(o.key), "%s", "general.architecture");
    snprintf(o.val_str, sizeof(o.val_str), "%s", arch.c_str());
    params.kv_overrides = { o, llama_model_kv_override {} };
}

static common_params restore_params(const common_params & params_in, bool unified) {
    return reuse_params(params_in, unified);
}

// X (80 tokens) leaves 81 tokens; C is those 81 tokens (the first token t1 of X last) and one more; Z is another request
struct restore_fixture {
    llama_tokens px;
    llama_tokens pz;
    json data_x;
    json data_z;
    json data_c;

    restore_fixture(int n_vocab) {
        px = make_tokens(80, 131, n_vocab);
        pz = make_tokens(30, 132, n_vocab);
        data_x = { { "n_predict", 2 }, { "temperature", 0.0 }, { "cache_prompt", true }, { "ignore_eos", true }, { "stream", true },
                   { "prompt_cache_key", "x" } };
        data_z = { { "n_predict", 2 }, { "temperature", 0.0 }, { "cache_prompt", true }, { "ignore_eos", true }, { "stream", true },
                   { "prompt_cache_key", "z" } };
        data_c = { { "n_predict", 1 }, { "temperature", 0.6 }, { "seed", 7 }, { "n_probs", 4 }, { "cache_prompt", true },
                   { "ignore_eos", true }, { "stream", true }, { "prompt_cache_key", "c" } };
    }

    llama_tokens pc(llama_token t1, int n_vocab) const {
        llama_tokens p = px;
        p.push_back(t1);
        p.push_back(make_tokens(1, 133, n_vocab)[0]);
        return p;
    }
};

// the reference id: <case>:<layout split|unified>:<arm>[:<t1>]; in the process of LLAMA_TEST_SCHED_REF
static int run_ref_child(const common_params & params_in, const std::string & id, const std::string & out) {
    std::vector<std::string> f;
    for (size_t p = 0; p <= id.size(); ) {
        const size_t q = std::min(id.find(':', p), id.size());
        f.push_back(id.substr(p, q - p));
        p = q + 1;
    }
    if (f.size() < 3 || (f[1] != "split" && f[1] != "unified")) {
        fprintf(stderr, "bad reference id %s\n", id.c_str());
        return 2;
    }
    const bool unified = f[1] == "unified";
    const llama_token t1 = f.size() > 3 ? atoi(f[3].c_str()) : LLAMA_TOKEN_NULL;

    common_params p = f[0] == "reuse" ? reuse_params(params_in, unified) : restore_params(params_in, unified);
    // LLAMA_TEST_SCHED_GPU: the requests of a restore reference have n_predict <= 2 (data_prompt, the fixture): mirror-only MTP contexts
    if (f[0] == "restore") {
        g_gate_mtp_mode = ":store-only";
    }
    int n_vocab = 0;
    {
        test_server srv0;
        if (!srv0.start(p)) {
            return 3;
        }
        n_vocab = llama_vocab_n_tokens(srv0.vocab);
        auto rd = srv0.post(0, make_tokens(4, 120, n_vocab), data_prompt);
        srv0.note_end(test_server::wait(*rd));
        srv0.stop();
    }

    std::vector<seq_req> reqs;
    int save = -1;
    int capture = -1;
    if (f[0] == "reuse") {
        const reuse_fixture fx(n_vocab);
        if (f[2] == "live") {
            reqs = { fx.x, fx.b };
        } else if (f[2] == "cache") {
            reqs = { fx.x, fx.z, fx.b };
        } else if (f[2] == "gen") {
            reqs = { fx.x, fx.b2(t1, n_vocab) };
        } else if (f[2] == "cold") {
            reqs = { fx.b };
        }
    } else if (f[0] == "restore") {
        const restore_fixture fx(n_vocab);
        save = 0;
        if (f[2] == "ref") {
            reqs = { { 0, fx.px, fx.data_x }, { 0, fx.pc(t1, n_vocab), fx.data_c } };
            capture = 1;
        } else if (f[2] == "order") {
            // Z in slot 1 takes the first cells, X in slot 0 the cells after them (no prompt cache: an idle slot keeps its cells); the
            // erase of slot 1 frees the first cells, so the row 81 of C goes into a cell before the rows of X (unified KV)
            reqs = { { 1, fx.pz, fx.data_z }, { 0, fx.px, fx.data_x }, { 0, fx.pc(t1, n_vocab), fx.data_c, 1 } };
            capture = 2;
            p.cache_ram_mib    = 0;
            p.cache_idle_slots = false;
        } else if (f[2] == "x") {
            reqs = { { 0, fx.px, fx.data_x } };
        }
    }
    if (reqs.empty()) {
        fprintf(stderr, "bad reference id %s\n", id.c_str());
        return 2;
    }
    printf("reference %s: fixture as in the parent, --sched-invariant %s (as parsed), kv_unified %d\n", id.c_str(), p.sched_invariant ? "on" : "off",
            (int) p.kv_unified);
#if defined(_WIN32)
    const int pid_self = 0;
#else
    const int pid_self = (int) getpid();
#endif
    const std::string name = string_format("reference %s %d", id.c_str(), pid_self);
    const auto run = run_seq(p, reqs, name.c_str(), "", save, capture);
    std::string trace_name = name;
    for (char & c : trace_name) {
        c = c == ' ' || c == ':' || c == ',' ? '-' : c;
    }
    const bool saved = (save < 0 || run.sf.ok) && (capture < 0 || run.sf_start.ok);
    const bool written = write_ref(out, run, reqs.size(), save >= 0 && run.sf.ok ? case_file(trace_name + ".slot") : "", capture >= 0);
    return all_completed(run, reqs.size()) && saved && written ? 0 : 1;
}

// reuse: a request starts from the longest valid prefix that the server holds, whoever computed it (the normal prefix reuse of a
// server). B (120 tokens, prompt_cache_key "b") comes after B0 (its own earlier request: the first 21 tokens of B, key "b", reusable up
// to its checkpoint at 17) in slot 0 and X (another conversation, key "x": the first 60 tokens of B and 20 of its own, reusable up to its
// checkpoint at 60) in slot 1. X is in its idle slot (live), or in the prompt cache (Z, key "z", took slot 1): then B gets a slot without
// that state and loads it. B must start at 60: the states that the server ranked for B (its trace), n_cache, and the first target and
// draft ubatch of the prompt of B. The reference is B in a process of its own that ran only X (and Z) before it, so that B there hits the
// same state of X (two hits of one prefix, not a hit and a cold start): the same start and ubatches, and with a KV stream per slot (the
// cells of B do not depend on the other slots) the same tokens and probabilities. Without a usable state (N, key "n", shares 10 tokens
// with B, its checkpoints are later; Z in slot 1) B starts at 0 with the ubatches, tokens and probabilities of B alone in a process of
// its own. A prefix may end with generated rows: B2 (the prompt of X, its first token and 39 more) starts from all 81 tokens of the state
// of X. The unified KV cache of the test preset runs the same requests without the comparison of bits (the cells of B there
// depend on the states of the other slots).
static void run_reuse(const common_params & params_in) {
    int n_vocab = 0;
    {
        test_server srv0;
        if (!srv0.start(reuse_params(params_in, false))) {
            check(false, "reuse: the server context loads the model");
            return;
        }
        n_vocab = llama_vocab_n_tokens(srv0.vocab);
        // a request makes sure that the loop of the server runs before it is stopped
        auto rd = srv0.post(0, make_tokens(4, 120, n_vocab), data_prompt);
        test_server::wait(*rd);
        srv0.stop();
    }
    const reuse_fixture fx(n_vocab);

    const int n_x  = (int) fx.px.size() + 1;  // X leaves its prompt and its first token
    const int n_b0 = 22;                      // B0 leaves its 21 tokens and its first token

    auto all_ok = [](const seq_run & r, size_t n) {
        bool ok = r.started && r.res.size() == n;
        for (const auto & q : r.res) {
            ok = ok && q.ok;
        }
        return ok;
    };
    auto starts_at = [](const std::vector<std::pair<llama_pos, int>> & segs, llama_pos p0) {
        bool ok = !segs.empty() && segs[0].first == p0;
        for (const auto & s : segs) {
            ok = ok && s.first >= p0;
        }
        return ok;
    };

    for (const bool unified : { false, true }) {
        const common_params p = reuse_params(params_in, unified);
        const char * lay = unified ? "unified KV" : "a KV stream per slot";
        const std::string lid = unified ? "unified" : "split";

        for (const bool cached : { false, true }) {
            const std::string arm = string_format("%s, X %s", lay, cached ? "in the prompt cache" : "in its slot");
            std::vector<seq_req> reqs = { fx.b0, fx.x };
            if (cached) {
                reqs.push_back(fx.z);
            }
            reqs.push_back(fx.b);
            const auto r   = run_seq(p, reqs, string_format("reuse: %s", arm.c_str()).c_str());
            const auto ref = run_ref(string_format("reuse:%s:%s", lid.c_str(), cached ? "cache" : "live"));
            const auto & rb = r.res.empty() ? test_server::stream_result() : r.res.back();

            printf("reuse: %s: B ranked%s; %s", arm.c_str(), cands_str(r.cands).c_str(), r.selected.c_str());
            printf("reuse: %s: B n_cache %d, slot %d, target%s, draft%s; reference n_cache %d, target%s\n", arm.c_str(), rb.n_cache, r.seq,
                    segs_str(r.tgt.segs).c_str(), segs_str(r.dft.segs).c_str(), ref.r.n_cache, segs_str(ref.tgt).c_str());
            check(all_ok(r, reqs.size()) && rb.toks.size() == 4 && ref.ok && ref.r.toks.size() == 4,
                    string_format("reuse: %s: every request completes, B sends 4 tokens, here and in the reference process%s%s", arm.c_str(),
                        ref.err.empty() ? "" : ": ", ref.err.c_str()));

            // the candidates: B0 (its own conversation) reusable to its checkpoint at 17, X (another conversation) reusable 60, nothing more
            int n_max = -1;
            bool has_own = false;
            bool has_x   = false;
            for (const auto & c : r.cands) {
                n_max   = std::max(n_max, c.n_reuse);
                has_own = has_own || (c.n_tokens == n_b0 && c.n_prefix == 21 && c.n_reuse == 17);
                has_x   = has_x   || (c.in_cache == cached && c.n_tokens == n_x && c.n_prefix == 60 && c.n_reuse == 60);
            }
            check(has_own && has_x && n_max == 60,
                    string_format("reuse: %s: the server ranked the state of B0 (reusable 17) and the state of X (reusable 60) for B, none more (max %d)", arm.c_str(), n_max));
            check(rb.n_cache == 60 && r.selected.find(string_format("n_reuse = 60 of %d prompt tokens, state of %d tokens in the %s", (int) fx.pb.size(), n_x, cached ? "cache" : "slot")) != std::string::npos,
                    string_format("reuse: %s: B starts from the 60 tokens of the state of X (n_cache %d)", arm.c_str(), rb.n_cache));
            if (cached) {
                check(r.loaded.find(string_format(": %d tokens, common prefix 60,", n_x)) != std::string::npos && r.seq == 0,
                        string_format("reuse: %s: B gets slot 0, which held B0, and the server loads the state of X into it (slot %d)", arm.c_str(), r.seq));
            }
            check(starts_at(r.tgt.segs, 60) && starts_at(r.dft.segs, 60), string_format("reuse: %s: the target and draft ubatches of the prompt of B start at 60, none below", arm.c_str()));
            check(ref.r.n_cache == 60 && ref.loaded == cached && ref.tgt == r.tgt.segs && ref.dft == r.dft.segs,
                    string_format("reuse: %s: the reference (without B0) starts B at 60 from the same kind of state with the same ubatches", arm.c_str()));
            if (!unified) {
                const int d = first_diff(rb, ref.r);
                check(rb.toks.size() == 4 && d < 0, string_format("reuse: %s: B sends the tokens and probabilities of the reference (first diff %d)", arm.c_str(), d));
            }
        }

        // a prefix with a generated token: B2 is the prompt of X, the first token of X and 39 more (key "b"); it reuses the whole state of
        // X, whose last row was a generated row
        {
            const std::string arm = string_format("%s, a prefix with a generated token", lay);
            const auto rx = run_seq(p, { fx.x }, string_format("reuse: %s, X", lay).c_str());
            const bool x_ok = rx.started && rx.res.size() == 1 && rx.res[0].ok && rx.res[0].toks.size() == 2;
            const llama_token t1 = x_ok ? rx.res[0].toks[0].tok : 0;
            const seq_req b2 = fx.b2(t1, n_vocab);
            const auto r   = run_seq(p, { fx.b0, fx.x, b2 }, string_format("reuse: %s", arm.c_str()).c_str());
            const auto ref = run_ref(string_format("reuse:%s:gen:%d", lid.c_str(), t1));
            const auto & rb = r.res.empty() ? test_server::stream_result() : r.res.back();

            printf("reuse: %s: B2 ranked%s; %s", arm.c_str(), cands_str(r.cands).c_str(), r.selected.c_str());
            printf("reuse: %s: B2 n_cache %d, slot %d, target%s, draft%s\n", arm.c_str(), rb.n_cache, r.seq, segs_str(r.tgt.segs).c_str(), segs_str(r.dft.segs).c_str());
            check(x_ok && b2.prompt.size() == 120 && all_ok(r, 3) && rb.toks.size() == 4 && ref.ok && ref.r.toks.size() == 4,
                    string_format("reuse: %s: every request completes, B2 sends 4 tokens, here and in the reference process%s%s", arm.c_str(),
                        ref.err.empty() ? "" : ": ", ref.err.c_str()));
            bool has_x = false;
            int n_max = -1;
            for (const auto & c : r.cands) {
                n_max = std::max(n_max, c.n_reuse);
                has_x = has_x || (!c.in_cache && c.n_tokens == n_x && c.n_prefix == n_x && c.n_reuse == n_x);
            }
            check(has_x && n_max == n_x && rb.n_cache == n_x,
                    string_format("reuse: %s: B2 starts from all %d tokens of the state of X, its generated token included (n_cache %d, max %d)", arm.c_str(), n_x, rb.n_cache, n_max));
            check(starts_at(r.tgt.segs, n_x) && starts_at(r.dft.segs, n_x) && ref.r.n_cache == n_x && ref.tgt == r.tgt.segs && ref.dft == r.dft.segs,
                    string_format("reuse: %s: the target and draft ubatches of B2 start at %d, none below, as in the reference (without B0)", arm.c_str(), n_x));
            if (!unified) {
                const int d = first_diff(rb, ref.r);
                check(rb.toks.size() == 4 && d < 0, string_format("reuse: %s: B2 sends the tokens and probabilities of the reference (first diff %d)", arm.c_str(), d));
            }
        }

        // no usable state: N shares 10 tokens with B, its checkpoints come later
        {
            const std::string arm = string_format("%s, no usable state", lay);
            const auto r    = run_seq(p, { fx.n, fx.z, fx.b }, string_format("reuse: %s", arm.c_str()).c_str());
            const auto cold = run_ref(string_format("reuse:%s:cold", lid.c_str()));
            const auto & rb = r.res.empty() ? test_server::stream_result() : r.res.back();

            printf("reuse: %s: B ranked%s; %s", arm.c_str(), cands_str(r.cands).c_str(), r.selected.c_str());
            printf("reuse: %s: B n_cache %d, target%s, draft%s; alone: target%s, draft%s\n", arm.c_str(), rb.n_cache, segs_str(r.tgt.segs).c_str(),
                    segs_str(r.dft.segs).c_str(), segs_str(cold.tgt).c_str(), segs_str(cold.dft).c_str());
            check(all_ok(r, 3) && rb.toks.size() == 4 && cold.ok && cold.r.toks.size() == 4,
                    string_format("reuse: %s: every request completes, B sends 4 tokens, here and alone in a process of its own%s%s", arm.c_str(),
                        cold.err.empty() ? "" : ": ", cold.err.c_str()));
            int n_max = -1;
            bool has_n = false;
            for (const auto & c : r.cands) {
                n_max = std::max(n_max, c.n_reuse);
                has_n = has_n || (c.n_prefix == 10 && c.n_reuse == 0);
            }
            check(has_n && n_max == 0, string_format("reuse: %s: the state of N shares 10 tokens with B and none is reusable (max %d)", arm.c_str(), n_max));
            check(rb.n_cache == 0 && r.selected.find("selected slot without reuse") != std::string::npos,
                    string_format("reuse: %s: B starts at 0 (n_cache %d)", arm.c_str(), rb.n_cache));
            check(starts_at(r.tgt.segs, 0) && starts_at(r.dft.segs, 0) && cold.r.n_cache == 0 && r.tgt.segs == cold.tgt && r.dft.segs == cold.dft,
                    string_format("reuse: %s: the target and draft ubatches of B start at 0 and are those of B alone", arm.c_str()));
            if (!unified) {
                const int d = first_diff(rb, cold.r);
                check(rb.toks.size() == 4 && d < 0, string_format("reuse: %s: B sends the tokens and probabilities of B alone (first diff %d)", arm.c_str(), d));
            }
        }
    }
}

// a description of where two blobs differ: the number of differing bytes, the first one and the 32-bit words there; empty if equal
static std::string blob_diff(const char * name, const std::vector<uint8_t> & a, const std::vector<uint8_t> & b) {
    if (a == b) {
        return "";
    }
    if (a.size() != b.size()) {
        return string_format(" [%s: sizes %zu, %zu]", name, a.size(), b.size());
    }
    size_t n = 0;
    size_t k = a.size();
    for (size_t i = 0; i < a.size(); i++) {
        if (a[i] != b[i]) {
            n++;
            k = std::min(k, i);
        }
    }
    const size_t w = k / 4 * 4;
    uint32_t va = 0;
    uint32_t vb = 0;
    if (w + 4 <= a.size()) {
        memcpy(&va, a.data() + w, 4);
        memcpy(&vb, b.data() + w, 4);
    }
    return string_format(" [%s: %zu of %zu bytes differ, the first at %zu, word %zu: %u here, %u in the reference]", name, n, a.size(), k, w / 4, va, vb);
}

// a blob of llama_state_seq_get_data in host memory (STAGED gives the same bytes): the magic io_magic of llama-context.cpp, the sequence
// it was taken from, then the state. The server takes its checkpoints so (LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, never ON_DEVICE, whose
// blob has the same header but keeps the data in the device memory of the source sequence)
static const uint32_t state_seq_io_magic = 0xaf143cd8;

// a checkpoint blob x of a slot against the blob y of the reference: with the magic on both sides (the host form) the word of the source
// sequence must be src_x in x and src_y in y and the other bytes equal; else (an unknown form) all bytes must be equal; an empty blob is
// never equal. host: both blobs have the magic
static bool same_ckpt_blob(const std::vector<uint8_t> & x, const std::vector<uint8_t> & y, uint32_t src_x, uint32_t src_y, bool & host) {
    host = false;
    if (x.empty() || y.empty()) {
        return false;
    }
    uint32_t mx = 0;
    uint32_t my = 0;
    if (x.size() >= 8 && y.size() >= 8) {
        memcpy(&mx, x.data(), 4);
        memcpy(&my, y.data(), 4);
    }
    host = mx == state_seq_io_magic && my == state_seq_io_magic;
    if (!host) {
        return x == y;
    }
    uint32_t sx = 0;
    uint32_t sy = 0;
    memcpy(&sx, x.data() + 4, 4);
    memcpy(&sy, y.data() + 4, 4);
    return x.size() == y.size() && sx == src_x && sy == src_y && memcmp(x.data() + 8, y.data() + 8, x.size() - 8) == 0;
}

//
// a sequence state by its logical rows: the KV cache sections (llama_kv_cache::state_write) as rows per layer and position, so that two
// states that hold the same rows in other cells compare equal and a changed row is named by its layer and position
//

// a KV cache section: per cell its position, sequences and ext, per layer the K and the V row of each cell (cells of all streams)
struct kv_section {
    struct cell {
        llama_pos            pos = -1;
        std::vector<int32_t> seq;
        std::vector<uint8_t> ext;
    };
    struct layer {
        int32_t type = -1;
        std::vector<std::vector<uint8_t>> rows; // per cell
    };
    std::vector<cell>     cells;
    std::vector<uint32_t> n_cells; // per stream (the cells above are those of all streams in stream order)
    std::vector<layer>    k;
    std::vector<layer>    v;
    // the header of the rows (llama_kv_cache::state_write_data), the same in each stream with cells
    uint32_t v_trans = 0;
    uint32_t n_rot_k = 0;
    uint32_t n_rot_v = 0;
};

// reads a KV cache section at d[p..end) with ext_size bytes of cell ext, with V rows or without (a cache of keys only, the indexer);
// p moves past it; false if it does not parse
static bool parse_kv_section(const std::vector<uint8_t> & d, size_t & p, size_t end, size_t ext_size, bool with_v, kv_section & out) {
    byte_reader r = { d, p, end };
    uint32_t n_stream = 0;
    if (!r.get(n_stream) || n_stream == 0 || n_stream > 64) {
        return false;
    }
    out = kv_section();
    for (uint32_t st = 0; st < n_stream; st++) {
        uint32_t n_cell = 0;
        if (!r.get(n_cell) || n_cell > (1u << 24)) {
            return false;
        }
        out.n_cells.push_back(n_cell);
        if (n_cell == 0) {
            continue;
        }
        const size_t c0 = out.cells.size();
        for (uint32_t i = 0; i < n_cell; i++) {
            kv_section::cell c;
            uint32_t n_seq = 0;
            if (!r.get(c.pos) || !r.get(n_seq) || n_seq > 64 || r.end - r.p < ext_size) {
                return false;
            }
            c.ext.assign(d.begin() + r.p, d.begin() + r.p + ext_size);
            r.p += ext_size;
            for (uint32_t j = 0; j < n_seq; j++) {
                int32_t sq = 0;
                if (!r.get(sq)) {
                    return false;
                }
                c.seq.push_back(sq);
            }
            out.cells.push_back(std::move(c));
        }
        uint32_t v_trans = 0;
        uint32_t n_layer = 0;
        uint32_t n_rot_k = 0;
        uint32_t n_rot_v = 0;
        if (!r.get(v_trans) || v_trans > 1 || !r.get(n_layer) || n_layer == 0 || n_layer > 1024 || !r.get(n_rot_k) || !r.get(n_rot_v)) {
            return false;
        }
        if (out.k.empty()) {
            out.k.resize(n_layer);
            out.v.resize(with_v ? n_layer : 0);
            out.v_trans = v_trans;
            out.n_rot_k = n_rot_k;
            out.n_rot_v = n_rot_v;
        } else if (out.k.size() != n_layer || out.v_trans != v_trans || out.n_rot_k != n_rot_k || out.n_rot_v != n_rot_v) {
            return false;
        }
        for (uint32_t il = 0; il < n_layer; il++) {
            int32_t  type   = -1;
            uint64_t n_row  = 0;
            if (!r.get(type) || type < 0 || type >= GGML_TYPE_COUNT || !r.get(n_row) || n_row == 0 || n_row > (1u << 24) ||
                    (r.end - r.p) / n_row < n_cell) {
                return false;
            }
            auto & l = out.k[il];
            l.type = type;
            l.rows.resize(c0);
            for (uint32_t i = 0; i < n_cell; i++) {
                l.rows.emplace_back(d.begin() + r.p, d.begin() + r.p + n_row);
                r.p += n_row;
            }
        }
        for (uint32_t il = 0; with_v && il < n_layer; il++) {
            int32_t type = -1;
            if (!r.get(type) || type < 0 || type >= GGML_TYPE_COUNT) {
                return false;
            }
            auto & l = out.v[il];
            l.type = type;
            l.rows.resize(c0 + n_cell);
            if (!v_trans) {
                uint64_t n_row = 0;
                if (!r.get(n_row) || n_row == 0 || n_row > (1u << 24) || (r.end - r.p) / n_row < n_cell) {
                    return false;
                }
                for (uint32_t i = 0; i < n_cell; i++) {
                    l.rows[c0 + i].assign(d.begin() + r.p, d.begin() + r.p + n_row);
                    r.p += n_row;
                }
            } else {
                // element j of every cell, then element j + 1: gathered into one row per cell
                uint32_t n_el = 0;
                uint32_t n_embd = 0;
                if (!r.get(n_el) || n_el == 0 || n_el > 64 || !r.get(n_embd) || n_embd == 0 || n_embd > (1u << 20) ||
                        (r.end - r.p) / ((size_t) n_el * n_embd) < n_cell) {
                    return false;
                }
                for (uint32_t j = 0; j < n_embd; j++) {
                    for (uint32_t i = 0; i < n_cell; i++) {
                        auto & row = l.rows[c0 + i];
                        row.insert(row.end(), d.begin() + r.p, d.begin() + r.p + n_el);
                        r.p += n_el;
                    }
                }
            }
        }
    }
    p = r.p;
    return true;
}

// the sections of a sequence state of this fixture's model (qwen4exp target and MTP draft: attention KV, recurrent state, k-pool record,
// indexer KV): attn and idx parsed, the recurrent section kept as bytes (one cell per sequence), any rest kept as bytes
struct seq_state_view {
    bool        ok = false;
    std::string err;
    size_t      ext_size = 0;
    kv_section  attn;
    std::vector<uint8_t> recr;         // the recurrent section (one cell per sequence: raw)
    bool        has_kpool = false;     // a k-pool record (QKPP) follows the recurrent section
    uint32_t    kpool_hdr[5] = {};     // kpool, pooled key size, row size (elements), order mode, n
    std::vector<std::pair<int32_t, llama_pos>> kpool; // its (sequence, valid position) pairs
    bool        has_idx = false;
    kv_section  idx;
    std::vector<uint8_t> rest;         // bytes after the parsed sections
};

// data: a state payload; skip: bytes before it (8 for a llama_state_seq_get_data blob: magic and sequence); two_part: the target layout
static seq_state_view parse_seq_state(const std::vector<uint8_t> & data, size_t skip, bool two_part) {
    seq_state_view res;
    if (data.size() < skip) {
        res.err = "too short";
        return res;
    }
    // the cell ext is 12 bytes with PLE / M-RoPE (llama_kv_cell_ext), else 0: take the size with which the attention section parses
    for (const size_t ext : { (size_t) 12, (size_t) 0 }) {
        size_t p = skip;
        kv_section attn;
        if (!parse_kv_section(data, p, data.size(), ext, true, attn)) {
            continue;
        }
        res.ext_size = ext;
        res.attn = std::move(attn);
        if (!two_part) {
            res.rest.assign(data.begin() + p, data.end());
            res.ok = true;
            return res;
        }
        // the k-pool record: magic, version, size, then kpool, key size, row size, order, n and n (sequence, position) pairs; the
        // indexer section after it must read to the end of the state
        const uint32_t qkpp = 0x50504b51;
        for (size_t t = p; t + 32 <= data.size(); t++) {
            uint32_t hdr[8];
            memcpy(&hdr[0], data.data() + t, 4);
            if (hdr[0] != qkpp) {
                continue;
            }
            memcpy(hdr, data.data() + t, sizeof(hdr));
            const uint32_t n = hdr[7];
            if (hdr[1] != 1 || n == 0 || n > 64 || hdr[2] != 5*sizeof(uint32_t) + n*2*sizeof(int32_t) || t + 32 + (size_t) n*8 > data.size()) {
                continue;
            }
            // the indexer cache keeps keys only; a cache with V rows is read too
            kv_section idx;
            bool idx_ok = false;
            for (const bool with_v : { false, true }) {
                size_t q = t + 32 + (size_t) n*8;
                if (parse_kv_section(data, q, data.size(), ext, with_v, idx) && q == data.size()) {
                    idx_ok = true;
                    break;
                }
            }
            if (!idx_ok) {
                continue;
            }
            res.recr.assign(data.begin() + p, data.begin() + t);
            res.has_kpool = true;
            memcpy(res.kpool_hdr, hdr + 3, sizeof(res.kpool_hdr));
            for (uint32_t i = 0; i < n; i++) {
                int32_t sq = 0;
                llama_pos pos = 0;
                memcpy(&sq, data.data() + t + 32 + i*8, 4);
                memcpy(&pos, data.data() + t + 32 + i*8 + 4, 4);
                res.kpool.push_back({ sq, pos });
            }
            res.has_idx = true;
            res.idx = std::move(idx);
            res.ok = true;
            return res;
        }
        res.err = "no k-pool record with an indexer section to the end after the attention section";
        return res;
    }
    res.err = "the attention section does not parse";
    return res;
}

// the parts of a state of this fixture's model (see parse_seq_state()): [skip, a) the attention section, [a, r) the recurrent section,
// [r, end) the k-pool record and the indexer section; false if it does not parse
static bool state_parts(const std::vector<uint8_t> & d, size_t skip, size_t & a, size_t & r) {
    const auto v = parse_seq_state(d, skip, true);
    size_t p = skip;
    kv_section attn;
    if (!v.ok || !v.has_kpool || !parse_kv_section(d, p, d.size(), v.ext_size, true, attn) || p + v.recr.size() > d.size()) {
        return false;
    }
    a = p;
    r = p + v.recr.size();
    return true;
}

// the recurrent section [a, r) of a state: the format word ("RS" << 16 | version << 8 | flags; flag 1: the cells carry rs_pend) of a
// state that names its layout, then the cell count and per cell its position first; an older state starts with its cell count (< 2^16).
// o gets the offset of the cell count; false for a format word of another version or flags, or a section too short for a cell
static bool recr_count_at(const std::vector<uint8_t> & st, size_t a, size_t r, size_t & o) {
    o = a;
    if (r < a || r > st.size()) {
        return false;
    }
    if (r - a >= 4) {
        uint32_t w0;
        memcpy(&w0, st.data() + a, 4);
        if ((w0 & 0xffff0000u) == 0x52530000u) {
            if (((w0 >> 8) & 0xffu) != 1 || (w0 & 0xfeu) != 0) {
                return false;
            }
            o = a + 4;
        }
    }
    return r - o >= 8;
}

// Inspect the saved format, not the backend name: a HIP build can use either rollback layout.
static int target_replay_flag(const std::vector<uint8_t> & data) {
    const auto state = parse_seq_state(data, 0, true);
    size_t count_offset;
    if (!state.ok || !state.has_kpool || !recr_count_at(state.recr, 0, state.recr.size(), count_offset) || count_offset != sizeof(uint32_t)) {
        return -1;
    }
    uint32_t format;
    memcpy(&format, state.recr.data(), sizeof(format));
    return format & 1;
}

// the rows of a k-pool indexer: the per-token key, then the pooled key (llama-memory-hybrid-idx.cpp kpool_access). A pooled key is read
// only through the pools of the current grouping (by the order of the positions, kpool members, the key in the row of the last member;
// "Orphaned pooled slots are never cleared" there): the pooled key of each full valid pool is compared, the pooled slot of any other row
// (an orphan, or the open pool at the end) is reported, not compared
struct idx_layout {
    size_t    key_bytes = 0; // the per-token part of a row
    uint32_t  kpool     = 0;
    llama_pos valid     = 0; // the pools that end before this position are valid (the k-pool record of both states)
};

// two KV sections by position: each of the positions 0..n_pos-1 once in each and no other (a position that both lack is not equal), per
// position the same sequence (seq_a in a, seq_b in b) and ext, the same row header and per layer the same K and V row; desc says what
// differs (the order of the cells is reported, it is not a difference). With an indexer layout the pooled key is compared only in the
// rows of the full valid pools, the other pooled slots are reported.
static bool same_kv_rows(const kv_section & a, const kv_section & b, int32_t seq_a, int32_t seq_b, llama_pos n_pos, std::string & desc,
        const idx_layout * il = nullptr) {
    std::map<llama_pos, size_t> ia;
    std::map<llama_pos, size_t> ib;
    bool ok = true;
    for (size_t i = 0; i < a.cells.size(); i++) {
        ok = ia.emplace(a.cells[i].pos, i).second && ok;
    }
    for (size_t i = 0; i < b.cells.size(); i++) {
        ok = ib.emplace(b.cells[i].pos, i).second && ok;
    }
    if (!ok) {
        desc += " [a position repeats]";
    }
    if (a.cells.empty() || b.cells.empty()) {
        desc += " [no cells]";
        return false;
    }
    auto exact = [n_pos](const std::map<llama_pos, size_t> & m, size_t n_cells) {
        return n_pos > 0 && m.size() == n_cells && m.size() == (size_t) n_pos && m.begin()->first == 0 && m.rbegin()->first == n_pos - 1;
    };
    if (!exact(ia, a.cells.size()) || !exact(ib, b.cells.size())) {
        desc += string_format(" [not each of the positions 0..%d once: %zu / %zu cells]", n_pos - 1, a.cells.size(), b.cells.size());
        ok = false;
    }
    if (a.v_trans != b.v_trans || a.n_rot_k != b.n_rot_k || a.n_rot_v != b.n_rot_v) {
        desc += string_format(" [row header: v_trans %u / %u, n_rot_k %u / %u, n_rot_v %u / %u]", a.v_trans, b.v_trans, a.n_rot_k, b.n_rot_k, a.n_rot_v, b.n_rot_v);
        ok = false;
    }
    std::vector<llama_pos> only_a;
    std::vector<llama_pos> only_b;
    for (const auto & [pos, i] : ia) {
        if (!ib.count(pos)) {
            only_a.push_back(pos);
        }
    }
    for (const auto & [pos, i] : ib) {
        if (!ia.count(pos)) {
            only_b.push_back(pos);
        }
    }
    if (!only_a.empty() || !only_b.empty()) {
        desc += string_format(" [positions only here %zu, only in the reference %zu]", only_a.size(), only_b.size());
        ok = false;
    }
    desc += string_format(" positions %d..%d (%zu)", ia.empty() ? -1 : ia.begin()->first, ia.empty() ? -1 : ia.rbegin()->first, ia.size());
    // the order of the cells: the first index where the positions differ
    size_t k = 0;
    while (k < a.cells.size() && k < b.cells.size() && a.cells[k].pos == b.cells[k].pos) {
        k++;
    }
    if (k < a.cells.size() || k < b.cells.size()) {
        desc += string_format(", cell order differs from index %zu (position %d here, %d in the reference)", k,
                k < a.cells.size() ? a.cells[k].pos : -1, k < b.cells.size() ? b.cells[k].pos : -1);
    } else {
        desc += ", same cell order";
    }
    int n_meta = 0;
    for (const auto & [pos, i] : ia) {
        if (!ib.count(pos)) {
            continue;
        }
        const auto & ca = a.cells[i];
        const auto & cb = b.cells[ib.at(pos)];
        if (ca.seq != std::vector<int32_t>{ seq_a } || cb.seq != std::vector<int32_t>{ seq_b } || ca.ext != cb.ext) {
            n_meta++;
        }
    }
    if (n_meta > 0) {
        desc += string_format(", %d positions with other sequences or ext", n_meta);
        ok = false;
    }
    if (a.k.size() != b.k.size() || a.v.size() != b.v.size()) {
        desc += string_format(", layers %zu / %zu", a.k.size(), b.k.size());
        return false;
    }
    // the positions that end a full valid pool (indexer only): rank r of the sorted positions ends pool r / kpool when r % kpool == kpool - 1
    std::set<llama_pos> pool_end;
    if (il != nullptr && il->kpool > 0) {
        size_t rank = 0;
        for (const auto & [pos, i] : ia) {
            if (rank % il->kpool == il->kpool - 1 && pos < il->valid) {
                pool_end.insert(pos);
            }
            rank++;
        }
    }
    int n_pooled = 0;
    int n_pooled_diff = 0;
    int n_orphan_diff = 0;
    llama_pos p_orphan = -1;
    for (int kv = 0; kv < 2; kv++) {
        const auto & la = kv == 0 ? a.k : a.v;
        const auto & lb = kv == 0 ? b.k : b.v;
        if (kv == 1 && la.empty() && lb.empty()) {
            break; // a cache of keys only
        }
        int n_rows = 0;
        int n_diff = 0;
        std::string per_layer;
        for (size_t l = 0; l < la.size(); l++) {
            int n_diff_l = 0;
            llama_pos p_first = -1;
            if (la[l].type != lb[l].type) {
                desc += string_format(", %s layer %zu type %d / %d", kv == 0 ? "K" : "V", l, la[l].type, lb[l].type);
                ok = false;
                continue;
            }
            for (const auto & [pos, i] : ia) {
                if (!ib.count(pos)) {
                    continue;
                }
                const auto & ra = la[l].rows[i];
                const auto & rb = lb[l].rows[ib.at(pos)];
                n_rows++;
                bool same = ra == rb;
                if (il != nullptr && kv == 0) {
                    const size_t kb = std::min(il->key_bytes, ra.size());
                    same = ra.size() == rb.size() && memcmp(ra.data(), rb.data(), kb) == 0;
                    const bool pooled_same = ra.size() == rb.size() && memcmp(ra.data() + kb, rb.data() + kb, ra.size() - kb) == 0;
                    if (pool_end.count(pos)) {
                        n_pooled++;
                        n_pooled_diff += !pooled_same;
                        same = same && pooled_same;
                    } else if (!pooled_same) {
                        n_orphan_diff++;
                        p_orphan = p_orphan < 0 ? pos : p_orphan;
                    }
                }
                if (!same) {
                    n_diff++;
                    n_diff_l++;
                    p_first = p_first < 0 ? pos : p_first;
                }
            }
            if (n_diff_l > 0) {
                per_layer += string_format(" %zu:%d@%d", l, n_diff_l, p_first);
            }
        }
        desc += string_format("; %s rows: %d of %d differ%s%s", kv == 0 ? "K" : "V", n_diff, n_rows, per_layer.empty() ? "" : " (layer:rows@first position)",
                per_layer.c_str());
        ok = ok && n_diff == 0 && n_rows > 0;
    }
    if (il != nullptr) {
        desc += string_format(" (key part per row; pooled keys of %d full valid pools: %d differ; pooled slots outside them, not compared: %d differ%s)", n_pooled,
                n_pooled_diff, n_orphan_diff, p_orphan < 0 ? "" : string_format(", the first at %d", p_orphan).c_str());
        ok = ok && n_pooled > 0;
    }
    return ok;
}

// the indexer cache of a state takes the cells of its attention cache on a restore (llama_memory_hybrid_idx::state_read reads the
// indexer into the attention layout): its cells must come in the order of the attention cells, stream by stream
static bool idx_aligned(const kv_section & attn, const kv_section & idx) {
    if (attn.n_cells != idx.n_cells || attn.cells.size() != idx.cells.size()) {
        return false;
    }
    for (size_t i = 0; i < attn.cells.size(); i++) {
        if (attn.cells[i].pos != idx.cells[i].pos || attn.cells[i].seq != idx.cells[i].seq) {
            return false;
        }
    }
    return true;
}

// two states of one sequence by their logical parts; n_pos: the positions of the state (each of 0..n_pos-1 once; the valid k-pool
// positions must be >= n_pos in both); seq_a / seq_b: the sequence of each; desc: per part what is equal or differs
static bool same_state_rows(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b, size_t skip, bool two_part, int32_t seq_a, int32_t seq_b,
        llama_pos n_pos, std::string & desc) {
    if (a.empty() || b.empty()) {
        desc += " [missing state]";
        return false;
    }
    const auto va = parse_seq_state(a, skip, two_part);
    const auto vb = parse_seq_state(b, skip, two_part);
    if (!va.ok || !vb.ok || va.ext_size != vb.ext_size) {
        desc += string_format(" [does not parse: %s / %s]", va.ok ? "ok" : va.err.c_str(), vb.ok ? "ok" : vb.err.c_str());
        return false;
    }
    bool ok = true;
    if (skip >= 8) {
        uint32_t ma = 0;
        uint32_t mb = 0;
        int32_t  sa = -1;
        int32_t  sb = -1;
        memcpy(&ma, a.data(), 4);
        memcpy(&mb, b.data(), 4);
        memcpy(&sa, a.data() + 4, 4);
        memcpy(&sb, b.data() + 4, 4);
        const bool hdr_ok = ma == state_seq_io_magic && mb == state_seq_io_magic && sa == seq_a && sb == seq_b;
        desc += hdr_ok ? " header ok;" : string_format(" [header %08x / %08x, sequence %d / %d]", ma, mb, sa, sb);
        ok = hdr_ok;
    }
    std::string d;
    const bool ok_attn = same_kv_rows(va.attn, vb.attn, seq_a, seq_b, n_pos, d);
    desc += string_format(" attention:%s %s;", d.c_str(), ok_attn ? "equal" : "DIFFERS");
    ok = ok && ok_attn;
    if (two_part) {
        const bool ok_recr = !va.recr.empty() && va.recr == vb.recr;
        desc += string_format(" recurrent %zu / %zu bytes %s;", va.recr.size(), vb.recr.size(), ok_recr ? "equal" : "DIFFER");
        bool ok_kpool = va.kpool.size() == 1 && vb.kpool.size() == 1 && va.kpool[0].first == seq_a && vb.kpool[0].first == seq_b &&
            va.kpool[0].second >= n_pos && vb.kpool[0].second >= n_pos;
        desc += string_format(" k-pool valid position %d / %d %s;", va.kpool.empty() ? -1 : va.kpool[0].second, vb.kpool.empty() ? -1 : vb.kpool[0].second,
                ok_kpool ? "both cover the state" : "DIFFER");
        // the indexer rows: key | pooled key, the pooled key in the row of the last member of each full pool (k-pool record of both)
        std::string di;
        bool ok_idx = va.has_idx && vb.has_idx && memcmp(va.kpool_hdr, vb.kpool_hdr, sizeof(va.kpool_hdr)) == 0 && !va.idx.k.empty() && !va.kpool.empty() &&
            !vb.kpool.empty();
        const bool al_a = va.has_idx && idx_aligned(va.attn, va.idx);
        const bool al_b = vb.has_idx && idx_aligned(vb.attn, vb.idx);
        if (ok_idx) {
            idx_layout lay;
            lay.key_bytes = ggml_row_size((ggml_type) va.idx.k[0].type, va.kpool_hdr[2] - va.kpool_hdr[1]);
            lay.kpool     = va.kpool_hdr[0];
            lay.valid     = std::min(va.kpool[0].second, vb.kpool[0].second);
            ok_idx = same_kv_rows(va.idx, vb.idx, seq_a, seq_b, n_pos, di, &lay);
        }
        desc += string_format(" indexer:%s; its cells in the order of the attention cells %s / %s %s;", di.c_str(), al_a ? "yes" : "NO", al_b ? "yes" : "NO",
                ok_idx && al_a && al_b ? "equal" : "DIFFERS");
        ok_idx = ok_idx && al_a && al_b;
        ok = ok && ok_recr && ok_kpool && ok_idx;
    }
    const bool ok_rest = va.rest == vb.rest;
    if (!va.rest.empty() || !vb.rest.empty()) {
        desc += string_format(" rest %zu / %zu bytes %s;", va.rest.size(), vb.rest.size(), ok_rest ? "equal" : "DIFFER");
    }
    return ok && ok_rest;
}

// two slot files by their logical parts: the target state, the draft state, the speculative state; desc names what differs
static bool same_slot_rows(const slot_file & a, const slot_file & b, int32_t seq_a, int32_t seq_b, llama_pos n_pos, std::string & desc) {
    if (!a.ok || !b.ok) {
        desc = " [no slot file]";
        return false;
    }
    std::string dt;
    std::string dd;
    const bool ok_tgt = same_state_rows(a.tgt, b.tgt, 0, true, seq_a, seq_b, n_pos, dt);
    const bool ok_dft = a.has_draft && b.has_draft && same_state_rows(a.dft, b.dft, 8, true, seq_a, seq_b, n_pos, dd);
    int n_spec = 0;
    for (size_t i = 0; i + 4 <= a.spec.size() && a.spec.size() == b.spec.size(); i += 4) {
        n_spec += memcmp(a.spec.data() + i, b.spec.data() + i, 4) != 0;
    }
    const bool ok_spec = !a.spec.empty() && a.spec == b.spec;
    desc = string_format(" tokens %zu / %zu %s | target:%s | draft:%s | speculative state %zu / %zu bytes, %d of %zu words differ", a.tokens.size(), b.tokens.size(),
            a.tokens == b.tokens ? "equal" : "DIFFER", dt.c_str(), dd.c_str(), a.spec.size(), b.spec.size(), n_spec, a.spec.size() / 4);
    return a.tokens == b.tokens && ok_tgt && ok_dft && ok_spec;
}

static void print_fail_states(const char * tag, const char * arm, const fail_run & r, const fail_run & ref) {
    for (int i = 0; i < 2; i++) {
        std::string dt;
        std::string dd;
        const llama_pos n_pos = std::min(r.n_pos[i], ref.n_pos[i]);
        int32_t seq = -1;
        if (r.st_tgt[i].size() >= 8) {
            memcpy(&seq, r.st_tgt[i].data() + 4, 4);
        }
        const bool ok_tgt = same_state_rows(r.st_tgt[i], ref.st_tgt[i], 8, true, seq, seq, n_pos, dt);
        const bool ok_dft = same_state_rows(r.st_dft[i], ref.st_dft[i], 8, true, seq, seq, n_pos, dd);
        printf("%s: %s: C%d (sequence %d, %d / %d positions) against the run without B, by layer and position (diagnostic, not a check): target %s:%s | draft %s:%s\n",
                tag, arm, i + 1, seq, r.n_pos[i], ref.n_pos[i], ok_tgt ? "equal" : "DIFFERS", dt.c_str(), ok_dft ? "equal" : "DIFFERS", dd.c_str());
    }
}

// restore: a state that the server restores holds what was saved, and goes on as the state it was saved from. X (80 tokens, key "x")
// leaves its prompt and its first token (81 tokens) in its slot; C is those 81 tokens and one more (n_predict 1). The reference is a
// process of its own that runs X and then C in slot 0: C goes on from the live state of X (it selects slot 0 by reuse, no load from the
// prompt cache) and does not depend on a restore; that process saves slot 0 after C. Arms: the prompt cache (X in slot 0, Z takes slot
// 0 and the state of X goes to the prompt cache, C in slot 0 loads it); a slot file (a process of its own runs X and saves slot 0, this
// process restores the file into slot 0 and runs C). In both C reuses the 81 tokens, sends the token and probabilities of the reference,
// and the slot file after C is that of the reference: tokens, target state, context checkpoints, draft context state and speculative
// state; the word of each checkpoint blob that names the slot it was taken from must be that slot. Across slots in the unified KV cache,
// compare rows by layer and position and report physical cell order separately. Only the CPU fixture needs a matching reduction order.
// The slot file without its draft section, with an empty speculative state, with one of another
// length, with a draft section that does not parse, with a draft state that does not end where the target state ends, or with tokens
// that do not end where the target state ends (the tokens of one file with the states of another), or with one part of the target or the
// draft state (attention, recurrent, indexer) that ends elsewhere, is not restored:
// SLOT_RESTORE fails with its reason and C starts at 0. A server without speculative decoding restores its own slot file (no draft
// section), and refuses the slot file of X (a draft state that it does not keep) and its own file with a draft section that does not parse.
// xslot_only (case restore-xslot, run only when named): the unified layout, cross-slot prompt cache reuse and a drafted continuation.
static void run_restore(const common_params & params_in, bool xslot_only = false) {
    // The short requests only mirror. The continuation below requires an active draft context.
    g_gate_mtp_mode = ":store-only";
    struct mode_reset {
        ~mode_reset() { g_gate_mtp_mode.clear(); }
    } mode_reset_at_end;
    int n_vocab = 0;
    {
        test_server srv0;
        // LLAMA_TEST_SCHED_GPU / xslot_only: the unified layout (one KV stream per slot is refused under --sched-invariant on gfx1103)
        if (!srv0.start(restore_params(params_in, sched_gpu() || xslot_only))) {
            check(false, "restore: the server context loads the model");
            return;
        }
        n_vocab = llama_vocab_n_tokens(srv0.vocab);
        // a request makes sure that the loop of the server runs before it is stopped
        auto rd = srv0.post(0, make_tokens(4, 130, n_vocab), data_prompt);
        srv0.note_end(test_server::wait(*rd));
        srv0.stop();
    }
    const restore_fixture fx(n_vocab);

    for (const bool unified : { false, true }) {
        // LLAMA_TEST_SCHED_GPU: one KV stream per slot is refused under --sched-invariant on gfx1103 (n_stream > 1), only unified runs
        if ((sched_gpu() || xslot_only) && !unified) {
            printf("restore: a KV stream per slot: not run (%s)\n", xslot_only ? "restore-xslot runs the unified layout" :
                    "LLAMA_TEST_SCHED_GPU: n_stream > 1 is refused under --sched-invariant");
            continue;
        }
        const common_params p = restore_params(params_in, unified);
        const char * lay = unified ? "unified KV" : "a KV stream per slot";
        const std::string lid = unified ? "unified" : "split";

        // the state of X in a process of its own: its first token and its slot file
        const auto rx = run_ref(string_format("restore:%s:x", lid.c_str()));
        const bool x_ok = rx.ok && rx.r.toks.size() == 2 && rx.sf.ok;
        check(x_ok && rx.sf.tokens.size() == fx.px.size() + 1 && rx.sf.has_draft,
                string_format("restore: %s: X completes in a process of its own, its slot file holds 81 tokens and a draft state (%zu tokens%s%s)", lay,
                    rx.sf.tokens.size(), rx.err.empty() ? "" : ", ", rx.err.c_str()));
        if (!x_ok) {
            continue;
        }
        const llama_token t1 = rx.r.toks[0].tok;
        const llama_tokens pc = fx.pc(t1, n_vocab);
        const int n_state = (int) pc.size() - 1;

        const auto ref = run_ref(string_format("restore:%s:ref:%d", lid.c_str(), t1));
        check(ref.ok && ref.r.n_cache == n_state && !ref.loaded && ref.selected.find(string_format("state of %d tokens in the slot", n_state)) != std::string::npos,
                string_format("restore: %s: in the reference C selects slot 0 by reuse with the live state of X, nothing is loaded (n_cache %d)", lay, ref.r.n_cache));
        check(ref.ok && ref.sf_start.ok && ref.start_slot == 0 && ref.sf_start.tokens.size() == (size_t) n_state,
                string_format("restore: %s: the reference saved slot %d when the prompt of C started: %zu tokens (%d)", lay, ref.start_slot, ref.sf_start.tokens.size(), n_state));

        // the state of X as its slot saves it: X in slot 1 here, X in slot 0 in its own process, by layer and position (the sequence of each
        // row is its slot)
        if (!xslot_only) {
            const auto r = run_seq(p, { { 1, fx.px, fx.data_x } }, string_format("restore: %s, X in slot 1", lay).c_str(), "", 1);
            std::string d;
            const bool ok = all_completed(r, 1) && same_slot_rows(r.sf, rx.sf, 1, 0, n_state, d);
            printf("restore: %s, X in slot 1 against X in slot 0 of its process:%s\n", lay, d.c_str());
            check(ok, string_format("restore: %s, X in slot 1: its saved state is that of X in slot 0 of its own process, by layer and position", lay));
        }

        // the checkpoint blobs (host form, see same_ckpt_blob()) name the slot that made the checkpoint: the checkpoints of X before
        // n_state come from the slot of X (x_slot), the one at n_state from C in slot 0, all of the reference from slot 0; the reader loads
        // by the slot it is given, so that word must be the producer and the rest must be equal. desc: the counts
        auto same_ckpts = [&](const slot_file & a, const slot_file & b, int x_slot, std::string & desc) {
            bool ok = a.ok && b.ok && !b.ckpts.empty() && a.ckpts.size() == b.ckpts.size();
            int n_host = 0;
            int n_raw  = 0;
            for (size_t i = 0; ok && i < a.ckpts.size(); i++) {
                const auto & u = a.ckpts[i];
                const auto & v = b.ckpts[i];
                const uint32_t src = u.n_tokens < n_state ? (uint32_t) x_slot : 0;
                bool host_tgt = false;
                bool host_dft = false;
                ok = u.n_tokens == v.n_tokens && u.pos_min == v.pos_min && u.pos_max == v.pos_max && same_ckpt_blob(u.tgt, v.tgt, src, 0, host_tgt) &&
                    same_ckpt_blob(u.dft, v.dft, src, 0, host_dft) && !u.spec.empty() && u.spec == v.spec;
                n_host += (int) host_tgt + (int) host_dft;
                n_raw  += (int) !host_tgt + (int) !host_dft;
            }
            desc = string_format("%zu, %zu; %d blobs in the host form with the producer word compared, %d compared byte by byte", a.ckpts.size(), b.ckpts.size(),
                    n_host, n_raw);
            return ok;
        };

        // the slot file after C against the reference: the tokens, the target state, the checkpoints, the draft and the speculative state
        // x_slot: the slot in which X ran in the arm (the reference ran it in slot 0)
        auto compare = [&](const char * arm, const seq_run & r, int x_slot, const ref_result & expected) {
            const auto & a = r.sf;
            const auto & b = ref.sf;
            const auto & end = expected.sf;
            const auto & rc = r.res.empty() ? test_server::stream_result() : r.res.back();
            printf("restore: %s, %s: C n_cache %d (reference %d); slot file: %s, %zu tokens, target %zu B, %zu checkpoints, draft %zu B, spec %zu B; "
                    "reference: %s, %zu tokens, target %zu B, %zu checkpoints, draft %zu B, spec %zu B\n", lay, arm, rc.n_cache, ref.r.n_cache,
                    a.ok ? "ok" : a.err.c_str(), a.tokens.size(), a.tgt.size(), a.ckpts.size(), a.dft.size(), a.spec.size(),
                    b.ok ? "ok" : b.err.c_str(), b.tokens.size(), b.tgt.size(), b.ckpts.size(), b.dft.size(), b.spec.size());
            check(rc.ok && ref.ok && rc.toks.size() == 1 && rc.n_cache == n_state,
                    string_format("restore: %s, %s: C completes and reuses the %d tokens of the state of X (%d)", lay, arm, n_state, rc.n_cache));
            const int d = first_diff(rc, expected.r);
            check(expected.ok && rc.toks.size() == 1 && expected.r.toks.size() == 1 && d < 0,
                    string_format("restore: %s, %s: C sends the token and probabilities of the reference (first diff %d)", lay, arm, d));
            if (&expected != &ref) {
                check(same_choices(rc, ref.r), "restore: C keeps the token and candidate order of the original live state across CPU layouts");
            }
            const llama_pos n_pos = (llama_pos) pc.size();
            check(a.ok && b.ok && a.tokens == pc && b.tokens == pc, string_format("restore: %s, %s: both slot files hold the %zu tokens of C", lay, arm, pc.size()));
            std::string why_tgt;
            // A cross-slot restore can place the last row before the prefix in the unified cache.
            const bool by_position = unified && x_slot != 0;
            const bool same_tgt = a.ok && end.ok && (by_position
                    ? same_state_rows(a.tgt, end.tgt, 0, true, 0, 0, n_pos, why_tgt)
                    : same_seq_state(a.tgt, end.tgt, n_pos, why_tgt));
            check(same_tgt, string_format("restore: %s, %s: the target state is that of the reference (%zu, %zu bytes;%s)", lay, arm, a.tgt.size(), end.tgt.size(), why_tgt.c_str()));
            std::string d_ckpts;
            const bool ckpts_ok = same_ckpts(a, b, x_slot, d_ckpts);
            check(ckpts_ok, string_format("restore: %s, %s: the context checkpoints are those of the reference, each blob taken from its producer slot (%s)", lay, arm,
                        d_ckpts.c_str()));
            std::string why_dft;
            const bool same_dft = a.has_draft && end.has_draft && (by_position
                    ? same_state_rows(a.dft, end.dft, 8, true, 0, 0, n_pos, why_dft)
                    : same_seq_state(a.dft, end.dft, n_pos, why_dft));
            check(same_dft, string_format("restore: %s, %s: the draft context state is that of the reference (%zu, %zu bytes;%s)", lay, arm, a.dft.size(), end.dft.size(), why_dft.c_str()));
            check(a.has_draft && end.has_draft && !end.spec.empty() && a.spec == end.spec,
                    string_format("restore: %s, %s: the speculative state is that of the reference (%zu, %zu bytes)", lay, arm, a.spec.size(), end.spec.size()));

            // by layer and position (the order of the cells is not compared): when the prompt of C started, before its first decode (the
            // restored state at position 81), and after C (its row at position 81 computed)
            std::string d_start;
            const bool ok_start = r.start_slot == 0 && r.sf_start.tokens.size() == (size_t) n_state && ref.sf_start.ok &&
                same_slot_rows(r.sf_start, ref.sf_start, 0, 0, n_state, d_start);
            printf("restore: %s, %s: when the prompt of C started (slot %d), against the reference:%s\n", lay, arm, r.start_slot, d_start.c_str());
            check(ok_start, string_format("restore: %s, %s: when the prompt of C started, before its first decode, slot 0 holds the state of X of the reference, by layer "
                        "and position", lay, arm));
            std::string d_ckpts_start;
            const bool ckpts_start = same_ckpts(r.sf_start, ref.sf_start, x_slot, d_ckpts_start);
            check(ckpts_start, string_format("restore: %s, %s: when the prompt of C started, the context checkpoints are those of the reference, each blob taken from its "
                        "producer slot (%s)", lay, arm, d_ckpts_start.c_str()));
            std::string d_end;
            const bool ok_end = same_slot_rows(a, end, 0, 0, n_pos, d_end);
            printf("restore: %s, %s: after C, against the reference:%s\n", lay, arm, d_end.c_str());
            check(ok_end, string_format("restore: %s, %s: after C the slot holds the state of the reference, by layer and position", lay, arm));
        };

        // the prompt cache
        if (!xslot_only) {
            const auto r = run_seq(p, { { 0, fx.px, fx.data_x }, { 0, fx.pz, fx.data_z }, { 0, pc, fx.data_c } }, string_format("restore: %s, prompt cache", lay).c_str(), "", 0, 2);
            check(r.loaded.find(string_format("loaded cached prompt into slot 0: %d tokens", n_state)) != std::string::npos,
                    string_format("restore: %s, prompt cache: the server loads the state of X from the prompt cache into slot 0", lay));
            compare("prompt cache", r, 0, ref);
        }

        // X and Z run in slot 1. C loads the state of X in slot 0.
        {
            const auto r = run_seq(p, { { 1, fx.px, fx.data_x }, { 1, fx.pz, fx.data_z }, { 0, pc, fx.data_c } },
                    string_format("restore: %s, prompt cache into another slot", lay).c_str(), "", 0, 2);
            check(r.loaded.find(string_format("loaded cached prompt into slot 0: %d tokens", n_state)) != std::string::npos,
                    string_format("restore: %s, prompt cache into another slot: the server loads the state of X (from slot 1) into slot 0", lay));
            // Only the scheduler-only CPU fixture needs a live reference with the same reduction order.
            const bool match_order = unified && !sched_gpu();
            const auto ro = match_order ? run_ref(string_format("restore:%s:order:%d", lid.c_str(), t1)) : ref_result{};
            compare("prompt cache into another slot", r, 1, match_order ? ro : ref);
            const auto & a = r.sf;
            const auto & b = ref.sf;
            std::string d = blob_diff("target", a.tgt, b.tgt) + blob_diff("draft", a.dft, b.dft) + blob_diff("spec", a.spec, b.spec);
            for (size_t i = 0; i < a.ckpts.size() && i < b.ckpts.size(); i++) {
                const auto & u = a.ckpts[i];
                const auto & v = b.ckpts[i];
                if (u.n_tokens != v.n_tokens || u.pos_min != v.pos_min || u.pos_max != v.pos_max || u.spec != v.spec) {
                    d += string_format(" [checkpoint %zu: n_tokens %lld / %lld, pos %d..%d / %d..%d, spec %s]", i, (long long) u.n_tokens, (long long) v.n_tokens,
                            u.pos_min, u.pos_max, v.pos_min, v.pos_max, u.spec == v.spec ? "equal" : "differs");
                }
                d += blob_diff(string_format("checkpoint %lld target", (long long) a.ckpts[i].n_tokens).c_str(), a.ckpts[i].tgt, b.ckpts[i].tgt);
                d += blob_diff(string_format("checkpoint %lld draft", (long long) a.ckpts[i].n_tokens).c_str(), a.ckpts[i].dft, b.ckpts[i].dft);
            }
            printf("restore: %s, prompt cache into another slot: differences from the reference in physical order (diagnostic only):%s\n", lay, d.empty() ? " none" : d.c_str());

            // In the reference, erasing Z leaves a hole before X. C fills it without a prompt-cache load.
            if (match_order) {
                const auto first_pos = [](const slot_file & f) {
                    const auto v = parse_seq_state(f.tgt, 0, true);
                    return v.ok && !v.attn.cells.empty() ? v.attn.cells[0].pos : -1;
                };
                const auto & rc = r.res.empty() ? test_server::stream_result() : r.res.back();
                const std::vector<std::pair<llama_pos, int>> row81 = { { n_state, 1 } };
                check(ro.ok && ro.r.toks.size() == 1 && ro.r.n_cache == n_state && !ro.loaded,
                        string_format("restore: %s, the reference without a restore: C completes and reuses the %d tokens of the live state of X, nothing is loaded "
                            "(n_cache %d, loaded %d%s%s)", lay, n_state, ro.r.n_cache, (int) ro.loaded, ro.err.empty() ? "" : ", ", ro.err.c_str()));
                check(ro.ok && ro.tgt == row81 && ro.dft == row81 && r.tgt.segs == row81 && r.dft.segs == row81,
                        string_format("restore: %s, the reference without a restore: C decodes only the row %d in the target and the draft, as in the arm (target%s, arm%s; "
                            "draft%s, arm%s)", lay, n_state, segs_out(ro.tgt).c_str(), segs_out(r.tgt.segs).c_str(), segs_out(ro.dft).c_str(),
                            segs_out(r.dft.segs).c_str()));
                std::string d_start;
                const bool start_eq = ro.ok && ro.sf_start.ok && ro.start_slot == 0 && r.sf_start.ok && same_slot_rows(ro.sf_start, r.sf_start, 0, 0, n_state, d_start);
                printf("restore: %s, the reference without a restore: when the prompt of C started (slot %d), against the arm:%s\n", lay, ro.start_slot, d_start.c_str());
                check(start_eq, string_format("restore: %s, the reference without a restore: when the prompt of C started, slot 0 holds the state of the arm at that "
                            "point, by layer and position", lay));
                check(ro.ok && first_pos(ro.sf) == n_state && first_pos(a) == n_state,
                        string_format("restore: %s, the reference without a restore: the row %d of C is the first cell of the state after C, as in the arm (%d, arm %d, "
                            "reference %d)", lay, n_state, first_pos(ro.sf), first_pos(a), first_pos(b)));
                std::string d_order;
                const bool rows_eq = ro.ok && same_slot_rows(ro.sf, a, 0, 0, (llama_pos) pc.size(), d_order);
                const int d_arm = ro.ok && !ro.r.toks.empty() && !rc.toks.empty() ? first_diff(ro.r, rc) : -2;
                const int d_ref = ro.ok && !ro.r.toks.empty() && !ref.r.toks.empty() ? first_diff(ro.r, ref.r) : -2;
                printf("restore: %s, the reference without a restore (diagnostic, not a check): C against the arm: first diff %d, against the reference: first diff %d "
                        "(-2: a side without tokens); its state after C against the arm by layer and position: %s%s\n", lay, d_arm, d_ref, rows_eq ? "equal" : "DIFFERS",
                        d_order.c_str());
            }
        }

        if (unified) {
            // Exercise drafting after the first restored row. The device reference has no neighbor or restore.
            g_gate_mtp_mode.clear();
            constexpr int n_predict = 16;
            json data = fx.data_c;
            data["n_predict"] = n_predict;
            const seq_req c = { 0, pc, data };
            const seq_req z = { 1, fx.pz, fx.data_z };
            const seq_req x = { 0, fx.px, fx.data_x };
            common_params live = p;
            std::vector<seq_req> requests = { x, c };
            if (!sched_gpu()) {
                // Match CPU reduction order by freeing the first cells before C, as in the one-row comparison.
                live.cache_ram_mib = 0;
                live.cache_idle_slots = false;
                requests = { z, x, c };
                requests.back().erase = 1;
            }
            const auto control = run_seq(live, requests, "restore-xslot-live", "", 0);
            const auto restored = run_seq(p, { { 1, fx.px, fx.data_x }, z, c }, "restore-xslot-cache", "", 0);
            const bool completed = all_completed(control, requests.size()) && all_completed(restored, 3);
            check(completed && control.loaded.empty() && restored.loaded.find(string_format("loaded cached prompt into slot 0: %d tokens", n_state)) != std::string::npos,
                    "restore-xslot: only the cross-slot continuation loads the cached prefix");
            if (completed) {
                const auto & a = control.res.back();
                const auto & b = restored.res.back();
                check(a.n_cache == n_state && b.n_cache == n_state && a.n_draft > 0 && a.n_draft == b.n_draft &&
                        a.toks.size() == n_predict && first_diff(a, b) == -1 && a.stop == b.stop,
                        "restore-xslot: full drafted continuation matches the live prefix, including probability bits");
                std::string reason;
                const bool same = same_slot_rows(restored.sf, control.sf, 0, 0, (llama_pos) pc.size() + n_predict - 1, reason);
                check(same, "restore-xslot: target, draft and pending after the continuation match by position:" + reason);
            }
            g_gate_mtp_mode = ":store-only";
        }
        if (xslot_only) {
            continue;
        }

        // the slot file of the process of X
        {
            const auto r = run_seq(p, { { 0, pc, fx.data_c } }, string_format("restore: %s, slot file", lay).c_str(), rx.slot_path, 0, 0);
            check(r.n_restored == n_state, string_format("restore: %s, slot file: the restore gives %d tokens (%d%s%s)", lay, n_state, r.n_restored,
                    r.err_restore.empty() ? "" : ", ", r.err_restore.c_str()));
            compare("slot file", r, 0, ref);
        }

        // a partial reuse: P (the first 70 tokens of X and 10 others) after X in slot 0 reuses the 60 tokens of the checkpoint of X at 60.
        // When its prompt starts, slot 0 holds those 60 tokens and the target and draft rows of the positions 0..59 only: the rows of X
        // after them are removed before the prompt start hook runs
        {
            const int n_part = 60;
            llama_tokens pp(fx.px.begin(), fx.px.begin() + 70);
            const llama_tokens tail = make_tokens(10, 134, n_vocab);
            pp.insert(pp.end(), tail.begin(), tail.end());
            const auto r = run_seq(p, { { 0, fx.px, fx.data_x }, { 0, pp, fx.data_c } }, string_format("restore: %s, partial reuse", lay).c_str(), "", -1, 1);
            const auto & rc = r.res.empty() ? test_server::stream_result() : r.res.back();
            check(all_completed(r, 2) && rc.n_cache == n_part, string_format("restore: %s, partial reuse: P completes and reuses the %d tokens of the checkpoint of X "
                        "(n_cache %d)", lay, n_part, rc.n_cache));
            // the positions of a section: "0..n-1" when it holds each of them once and no other
            auto positions = [](const kv_section & k, int n, bool & ok) {
                std::set<llama_pos> pos;
                for (const auto & c : k.cells) {
                    pos.insert(c.pos);
                }
                ok = ok && (int) k.cells.size() == n && (int) pos.size() == n && !pos.empty() && *pos.begin() == 0 && *pos.rbegin() == n - 1;
                return pos.empty() ? std::string("none") : string_format("%d..%d (%zu cells)", *pos.begin(), *pos.rbegin(), k.cells.size());
            };
            const auto vt = parse_seq_state(r.sf_start.tgt, 0, true);
            const auto vd = parse_seq_state(r.sf_start.dft, 8, true);
            bool ok = r.sf_start.ok && r.start_slot == 0 && r.sf_start.has_draft && vt.ok && vd.ok &&
                r.sf_start.tokens == llama_tokens(fx.px.begin(), fx.px.begin() + n_part);
            const std::string ta = positions(vt.attn, n_part, ok);
            const std::string ti = positions(vt.idx,  n_part, ok);
            const std::string da = positions(vd.attn, n_part, ok);
            const std::string di = positions(vd.idx,  n_part, ok);
            const std::string d  = string_format("target attention %s, indexer %s; draft attention %s, indexer %s", ta.c_str(), ti.c_str(), da.c_str(), di.c_str());
            check(ok, string_format("restore: %s, partial reuse: when the prompt of P started, slot %d holds its %d tokens and the target and draft rows of the positions "
                        "0..%d only (%zu tokens; %s)", lay, r.start_slot, n_part, n_part - 1, r.sf_start.tokens.size(), d.c_str()));
        }

        // an empty slot of a new server: its slot file (no rows, the speculative state of an empty slot) is restored by another new
        // server with 0 tokens, and C starts at 0
        const auto empty_slot = run_seq(p, {}, string_format("restore: %s, empty slot", lay).c_str(), "", 0);
        {
            const auto r = run_seq(p, { { 0, pc, fx.data_c } }, string_format("restore: %s, empty slot file", lay).c_str(), empty_slot.slot_path);
            const auto & rc = r.res.empty() ? test_server::stream_result() : r.res.back();
            check(empty_slot.sf.ok && empty_slot.sf.tokens.empty() && empty_slot.sf.has_draft && r.n_restored == 0 && rc.ok && rc.n_cache == 0,
                    string_format("restore: %s, empty slot file: saved (%zu tokens, draft section %d) and restored with 0 tokens (restore %d%s%s, n_cache %d)", lay,
                        empty_slot.sf.tokens.size(), (int) empty_slot.sf.has_draft, r.n_restored, r.err_restore.empty() ? "" : ": ", r.err_restore.c_str(), rc.n_cache));
        }

        // a refused restore leaves nothing: a save right after it is the save of an empty slot of a new server (the valid position of the
        // k-pool record may differ: both cover the 0 positions of the state, see same_seq_state()); returns that run
        auto check_saved_after_refusal = [&](const std::string & arm, const std::string & path) {
            auto rs = run_seq(p, {}, string_format("restore: %s, %s, saved after the refusal", lay, arm.c_str()).c_str(), path, 0);
            const auto & e = empty_slot.sf;
            std::string why_t;
            std::string why_d;
            const bool same_t = rs.sf.ok && e.ok && same_seq_state(rs.sf.tgt, e.tgt, 0, why_t);
            const bool same_d = rs.sf.ok && e.ok && rs.sf.has_draft && e.has_draft && same_seq_state(rs.sf.dft, e.dft, 0, why_d);
            check(rs.n_restored == -1 && rs.sf.ok && e.ok && rs.sf.tokens.empty() && same_t && rs.sf.ckpts.empty() && same_d && !e.spec.empty() && rs.sf.spec == e.spec,
                    string_format("restore: %s, %s: a save right after the refusal is that of an empty slot (%zu tokens, %zu checkpoints, target%s, draft%s, "
                        "speculative state %s)", lay, arm.c_str(), rs.sf.tokens.size(), rs.sf.ckpts.size(), why_t.c_str(), why_d.c_str(),
                        rs.sf.spec == e.spec ? "equal" : "differs"));
            return rs;
        };

        auto file_bytes = [](const std::string & path) {
            std::vector<uint8_t> data;
            if (FILE * f = fopen(path.c_str(), "rb")) {
                uint8_t buf[65536];
                size_t nr;
                while ((nr = fread(buf, 1, sizeof(buf), f)) > 0) {
                    data.insert(data.end(), buf, buf + nr);
                }
                fclose(f);
            }
            return data;
        };

        // Write the declared sizes and payloads. A truncated file is cut after this step.
        auto append_draft_section = [](std::vector<uint8_t> & out, uint32_t version, const std::vector<uint8_t> & dft,
                                       const std::vector<uint8_t> & spec, size_t n_spec) {
            GGML_ASSERT(n_spec <= spec.size());
            auto put = [&](const auto & value) {
                const auto * bytes = reinterpret_cast<const uint8_t *>(&value);
                out.insert(out.end(), bytes, bytes + sizeof(value));
            };
            put(slot_draft_magic);
            put(version);
            put(uint64_t(dft.size()));
            out.insert(out.end(), dft.begin(), dft.end());
            put(uint64_t(n_spec));
            out.insert(out.end(), spec.begin(), spec.begin() + n_spec);
        };

        // the tokens of one slot file with the states of another: the tokens of X with the states of the empty slot, no tokens with the
        // states of X. The target rows must end where the tokens end: the restore fails with the two ends, a save right after the refusal
        // is empty, and C after the refusal starts at 0 (C runs only after a refusal: with the tokens of X and no rows it would reuse 81
        // tokens without their rows)
        {
            const auto data_x = file_bytes(rx.slot_path);
            const auto data_e = file_bytes(empty_slot.slot_path);
            // the file header: the magic, the version, the count of the token list, then the token list (llama_state_seq_save_file)
            auto n_head = [](const std::vector<uint8_t> & d) {
                uint32_t n_tok = 0;
                if (d.size() >= 12) {
                    memcpy(&n_tok, d.data() + 8, 4);
                }
                return d.size() >= 12 && (d.size() - 12) / 4 > n_tok ? 12 + (size_t) n_tok * 4 : (size_t) 0;
            };
            const size_t hx = n_head(data_x);
            const size_t he = n_head(data_e);
            const bool ok_in = rx.sf.ok && empty_slot.sf.ok && hx > 0 && he > 0;
            struct mix {
                const char *                 name;
                const std::vector<uint8_t> * head;
                size_t                       n_head;
                const std::vector<uint8_t> * body;
                size_t                       n_skip;
                const slot_file *            tokens_of;
                const slot_file *            states_of;
                llama_pos                    pos_tgt;
                llama_pos                    pos_tok;
            };
            const std::vector<mix> mixes = {
                { "with the tokens of X and the states of an empty slot", &data_x, hx, &data_e, he, &rx.sf, &empty_slot.sf, -1, n_state - 1 },
                { "with no tokens and the states of X",                   &data_e, he, &data_x, hx, &empty_slot.sf, &rx.sf, n_state - 1, -1 },
            };
            // writes out (if ok_out) as the slot file of the arm and checks: it reads as written (read_ok), a save right after the restore is
            // that of an empty slot, the restore fails with err, and C after the refusal starts at 0 (C runs only after a refusal)
            auto check_refused = [&](const char * name, const std::vector<uint8_t> & out, bool ok_out, const std::function<bool(const slot_file &)> & read_ok,
                    const std::string & err) {
                const std::string arm = string_format("slot file %s", name);
                std::string nm = name;
                for (char & c : nm) {
                    c = c == ' ' ? '-' : c;
                }
                const std::string path = case_file(string_format("restore-%s-%s.slot", lid.c_str(), nm.c_str()));
                bool written = false;
                if (ok_out) {
                    if (FILE * f = fopen(path.c_str(), "wb")) {
                        written = fwrite(out.data(), 1, out.size(), f) == out.size();
                        written = fclose(f) == 0 && written;
                    }
                }
                const auto sf = read_slot_file(path);
                check(written && sf.ok && read_ok(sf), string_format("restore: %s, %s: the file reads as written (%zu tokens)", lay, arm.c_str(), sf.tokens.size()));

                const auto rs = check_saved_after_refusal(arm, path);
                check(rs.n_restored == -1 && rs.err_restore == err, string_format("restore: %s, %s: the restore fails with \"%s\" (restore %d%s%s)", lay, arm.c_str(),
                            err.c_str(), rs.n_restored, rs.err_restore.empty() ? "" : ": ", rs.err_restore.c_str()));
                if (rs.n_restored == -1) {
                    const auto r = run_seq(p, { { 0, pc, fx.data_c } }, string_format("restore: %s, %s", lay, arm.c_str()).c_str(), path);
                    const auto & rc = r.res.empty() ? test_server::stream_result() : r.res.back();
                    check(r.n_restored == -1 && rc.ok && rc.n_cache == 0, string_format("restore: %s, %s: after the refusal C starts at 0 (restore %d, n_cache %d)", lay,
                                arm.c_str(), r.n_restored, rc.n_cache));
                } else {
                    check(false, string_format("restore: %s, %s: after the refusal C starts at 0 (not run: the restore was not refused)", lay, arm.c_str()));
                }
            };

            for (const mix & m : mixes) {
                std::vector<uint8_t> out(m.head->begin(), m.head->begin() + m.n_head);
                out.insert(out.end(), m.body->begin() + m.n_skip, m.body->end());
                check_refused(m.name, out, ok_in, [&](const slot_file & sf) {
                    return sf.tokens == m.tokens_of->tokens && sf.tgt == m.states_of->tgt && sf.has_draft && m.states_of->has_draft && sf.dft == m.states_of->dft &&
                        sf.spec == m.states_of->spec;
                }, string_format("Unable to restore slot: the target state of the slot save file ends at position %d, its tokens at %d", m.pos_tgt, m.pos_tok));
            }

            // the parts of a state on their own (llama_memory_seq_ends_at()): the smaller end of the attention and the recurrent part is the
            // end of the tokens, one part ends elsewhere. X's target state with its recurrent cell at 81 (attention and indexer end at 80);
            // the recurrent section of X with the attention and indexer sections of an empty slot and no tokens; X's draft state with its
            // recurrent cell at 81. The restore fails with the position where the tokens (the target state) end
            {
                bool ok_parts = ok_in;
                // a copy of the state st whose one recurrent cell is at pos (it was at pos - 1)
                auto recr_at = [&ok_parts](std::vector<uint8_t> st, size_t skip, llama_pos pos) {
                    size_t a = 0;
                    size_t r = 0;
                    size_t o = 0;
                    uint32_t n_cell = 0;
                    llama_pos p_old = -1;
                    ok_parts = ok_parts && state_parts(st, skip, a, r) && recr_count_at(st, a, r, o);
                    if (ok_parts) {
                        memcpy(&n_cell, st.data() + o, 4);
                        memcpy(&p_old, st.data() + o + 4, 4);
                        ok_parts = n_cell == 1 && p_old == pos - 1;
                    }
                    if (ok_parts) {
                        memcpy(st.data() + o + 4, &pos, 4);
                    }
                    return st;
                };
                const auto & sx = rx.sf;
                const auto & se = empty_slot.sf;

                const std::vector<uint8_t> tgt_81 = recr_at(sx.tgt, 0, n_state);
                std::vector<uint8_t> out_81(data_x.begin(), data_x.begin() + hx);
                out_81.insert(out_81.end(), tgt_81.begin(), tgt_81.end());
                if (ok_parts && hx + sx.tgt.size() <= data_x.size()) {
                    out_81.insert(out_81.end(), data_x.begin() + hx + sx.tgt.size(), data_x.end());
                }

                size_t ax = 0;
                size_t rx_end = 0;
                size_t ae = 0;
                size_t re = 0;
                ok_parts = ok_parts && state_parts(sx.tgt, 0, ax, rx_end) && state_parts(se.tgt, 0, ae, re) && he + se.tgt.size() <= data_e.size();
                std::vector<uint8_t> tgt_e(se.tgt.begin(), se.tgt.begin() + (ok_parts ? ae : 0));
                if (ok_parts) {
                    tgt_e.insert(tgt_e.end(), sx.tgt.begin() + ax, sx.tgt.begin() + rx_end);
                    tgt_e.insert(tgt_e.end(), se.tgt.begin() + re, se.tgt.end());
                }
                std::vector<uint8_t> out_e(data_e.begin(), data_e.begin() + he);
                out_e.insert(out_e.end(), tgt_e.begin(), tgt_e.end());
                if (ok_parts) {
                    out_e.insert(out_e.end(), data_e.begin() + he + se.tgt.size(), data_e.end());
                }

                // the draft section is the last one: the magic, the version, and the two buffers with their sizes
                const std::vector<uint8_t> dft_81 = recr_at(sx.dft, 8, n_state);
                const size_t n_dft = 4 + 4 + 8 + sx.dft.size() + 8 + sx.spec.size();
                ok_parts = ok_parts && sx.has_draft && n_dft < data_x.size();
                std::vector<uint8_t> out_d(data_x.begin(), data_x.end() - (ok_parts ? n_dft : 0));
                if (ok_parts) {
                    append_draft_section(out_d, 1, dft_81, sx.spec, sx.spec.size());
                }

                auto err_tgt = [](llama_pos pos) {
                    return string_format("Unable to restore slot: the parts of the target state of the slot save file do not all end at position %d, where its tokens end", pos);
                };
                check_refused("with the recurrent cell of X at 81", out_81, ok_parts, [&](const slot_file & sf) {
                    return sf.tokens == sx.tokens && sf.tgt == tgt_81 && sf.ckpts.size() == sx.ckpts.size() && sf.has_draft && sf.dft == sx.dft;
                }, err_tgt(n_state - 1));
                check_refused("with no tokens and only the recurrent cell of X", out_e, ok_parts, [&](const slot_file & sf) {
                    return sf.tokens.empty() && sf.tgt == tgt_e && sf.ckpts.empty() && sf.has_draft && sf.dft == se.dft;
                }, err_tgt(-1));
                check_refused("with the recurrent cell of the draft of X at 81", out_d, ok_parts, [&](const slot_file & sf) {
                    return sf.tokens == sx.tokens && sf.tgt == sx.tgt && sf.has_draft && sf.dft == dft_81 && sf.spec == sx.spec;
                }, string_format("Unable to restore slot: the parts of the draft state of the slot save file do not all end at position %d, where the target state ends",
                    n_state - 1));
            }
        }

        // the slot file of X with its draft section changed: without it, with an empty speculative state, with one of 4 bytes less, cut
        // short by the end of the file, with a section that does not parse (version 2), with the draft state of C (82 positions) for the
        // target state of X (81): the restore fails with its reason, C starts at 0, and a save right after the refusal is empty
        {
            const auto & sf = rx.sf;
            const std::vector<uint8_t> data = file_bytes(rx.slot_path);
            // the draft section is the last one: the magic, the version, and the two buffers with their sizes
            const size_t n_dft = sf.has_draft ? 4 + 4 + 8 + sf.dft.size() + 8 + sf.spec.size() : 0;
            const bool ok_in = sf.ok && sf.has_draft && sf.spec.size() >= 4 && n_dft < data.size() && ref.sf.ok && ref.sf.has_draft;
            check(ok_in, string_format("restore: %s: the slot files of X and of the reference have a draft section, the speculative state of X holds at least 4 bytes (%zu)",
                        lay, sf.spec.size()));
            const std::string err_none    = "Unable to restore slot: the slot save file has no draft state for this server";
            const std::string err_invalid = "Unable to restore slot: the draft state section of the slot save file is invalid";
            const std::string err_spec    = "Unable to restore slot: the speculative state of the slot save file does not fit this server";
            const std::string err_pos     = string_format("Unable to restore slot: the draft state of the slot save file ends at position %d, the target state at %d",
                    n_state, n_state - 1);

            // n_cut: bytes cut from the end of the file after the section is written (the file ends inside the section)
            struct variant {
                const char *                 name;
                bool                         trailer;
                uint32_t                     version;
                const std::vector<uint8_t> * dft;
                size_t                       n_spec;
                size_t                       n_cut;
                std::string                  err;
            };
            const size_t n_spec = sf.spec.size();
            const std::vector<variant> variants = {
                { "without the draft state",                                     false, 1, &sf.dft,     0,                      0, err_none    },
                { "with an empty speculative state",                             true,  1, &sf.dft,     0,                      0, err_spec    },
                { "with a speculative state of 4 bytes less (its size says so)", true,  1, &sf.dft,     ok_in ? n_spec - 4 : 0, 0, err_spec    },
                { "that ends 4 bytes before the end of its draft section",       true,  1, &sf.dft,     n_spec,                 4, err_invalid },
                { "with a draft section of version 2",                           true,  2, &sf.dft,     n_spec,                 0, err_invalid },
                { "with the draft state of C",                                   true,  1, &ref.sf.dft, n_spec,                 0, err_pos     },
            };
            for (const variant & v : variants) {
                const std::string arm = string_format("slot file %s", v.name);
                std::vector<uint8_t> cut(data.begin(), data.end() - (ok_in ? n_dft : 0));
                if (v.trailer && ok_in) {
                    append_draft_section(cut, v.version, *v.dft, sf.spec, v.n_spec);
                    cut.resize(cut.size() - v.n_cut);
                }
                std::string nm = v.name;
                for (char & c : nm) {
                    c = c == ' ' ? '-' : c;
                }
                const std::string path_cut = case_file(string_format("restore-%s-x-%s.slot", lid.c_str(), nm.c_str()));
                bool written = ok_in;
                if (written) {
                    if (FILE * f = fopen(path_cut.c_str(), "wb")) {
                        written = fwrite(cut.data(), 1, cut.size(), f) == cut.size();
                        written = fclose(f) == 0 && written;
                    } else {
                        written = false;
                    }
                }
                // the reader of this test takes only version 1 and whole sections: a section of version 2 or one that the file cuts short is
                // not found, its bytes read as a part of the target state
                const auto sf_cut = read_slot_file(path_cut);
                const bool readable = v.version == 1 && v.n_cut == 0 ? sf_cut.has_draft == v.trailer && (!v.trailer || (sf_cut.dft == *v.dft && sf_cut.spec.size() == v.n_spec)) :
                    !sf_cut.has_draft;
                check(written && sf_cut.ok && sf_cut.tokens == sf.tokens && (v.version != 1 || v.n_cut > 0 || sf_cut.ckpts.size() == sf.ckpts.size()) && readable,
                        string_format("restore: %s, %s: the file of X reads as written", lay, arm.c_str()));

                const auto r = run_seq(p, { { 0, pc, fx.data_c } }, string_format("restore: %s, %s", lay, arm.c_str()).c_str(), path_cut);
                const auto & rc = r.res.empty() ? test_server::stream_result() : r.res.back();
                printf("restore: %s, %s: restore %d%s%s, C n_cache %d\n", lay, arm.c_str(), r.n_restored, r.err_restore.empty() ? "" : ": ",
                        r.err_restore.c_str(), rc.n_cache);
                check(r.n_restored == -1 && r.err_restore == v.err && rc.ok && rc.n_cache == 0,
                        string_format("restore: %s, %s: the restore fails with \"%s\" and C starts at 0 (restore %d, n_cache %d)", lay, arm.c_str(), v.err.c_str(),
                            r.n_restored, rc.n_cache));
                check_saved_after_refusal(arm, path_cut);
            }
        }

        // switch off: the slot file is restored as before (no check of its draft section): the file of X with the draft state of C and
        // the file of X restore 81 tokens, C reuses them
        {
            common_params p_off = p;
            p_off.sched_invariant = false;
            const std::string path_c = case_file(string_format("restore-%s-x-with-the-draft-state-of-C.slot", lid.c_str()));
            for (const auto & [arm, path] : { std::make_pair(std::string("slot file of X"), rx.slot_path), std::make_pair(std::string("slot file of X with the draft state of C"), path_c) }) {
                const auto r = run_seq(p_off, { { 0, pc, fx.data_c } }, string_format("restore: %s, switch off, %s", lay, arm.c_str()).c_str(), path);
                const auto & rc = r.res.empty() ? test_server::stream_result() : r.res.back();
                check(!p_off.sched_invariant && r.n_restored == n_state && rc.ok && rc.n_cache == n_state,
                        string_format("restore: %s, switch off, %s: restored and C reuses its %d tokens (restore %d%s%s, n_cache %d)", lay, arm.c_str(), n_state,
                            r.n_restored, r.err_restore.empty() ? "" : ": ", r.err_restore.c_str(), rc.n_cache));
            }
        }

        // an n-gram draft keeps no draft state: with the MTP draft under the switch the server starts and restores the slot file of X. Its
        // drafts are not longer than the 3 recurrent-state snapshots of the target (n-gram and m-gram of 3): the switch refuses longer ones
        {
            common_params pg = p;
            pg.speculative.types = { COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
            pg.speculative.ngram_simple.size_n = 3;
            pg.speculative.ngram_simple.size_m = 3;
            const auto r = run_seq(pg, { { 0, pc, fx.data_c } }, string_format("restore: %s, ngram-simple and draft-mtp, slot file", lay).c_str(), rx.slot_path);
            const auto & rc = r.res.empty() ? test_server::stream_result() : r.res.back();
            check(pg.sched_invariant && r.started && r.n_restored == n_state && rc.ok && rc.n_cache == n_state,
                    string_format("restore: %s, the switch with ngram-simple (n-gram 3, m-gram 3) and draft-mtp: the server starts, restores the slot file of X and C reuses its %d tokens "
                        "(started %d, restore %d%s%s, n_cache %d)", lay, n_state, (int) r.started, r.n_restored, r.err_restore.empty() ? "" : ": ",
                        r.err_restore.c_str(), rc.n_cache));
        }

        // a server without speculative decoding (no draft context, no speculative state): its own slot file of X has no draft section and
        // is restored; the slot file of X with a draft state, and its own file with a draft section that does not parse, are not
        {
            common_params pn = p;
            pn.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE };
            pn.load_mtp          = true; // the model file has MTP layers, they are loaded and not used
            const auto xn = run_seq(pn, { { 0, fx.px, fx.data_x } }, string_format("restore: %s, no draft, X", lay).c_str(), "", 0);
            const bool xn_ok = all_completed(xn, 1) && xn.res[0].toks.size() == 2 && xn.sf.ok && !xn.slot_path.empty();
            check(xn_ok && xn.sf.tokens.size() == fx.px.size() + 1 && !xn.sf.has_draft,
                    string_format("restore: %s, no draft: X completes, its slot file holds 81 tokens and no draft section (%zu tokens, draft section %d)", lay,
                        xn.sf.tokens.size(), (int) xn.sf.has_draft));
            if (xn_ok) {
                const llama_tokens pcn = fx.pc(xn.res[0].toks[0].tok, n_vocab);

                // its own file: restored, C goes on from it
                {
                    const auto r = run_seq(pn, { { 0, pcn, fx.data_c } }, string_format("restore: %s, no draft, own slot file", lay).c_str(), xn.slot_path);
                    const auto & rc = r.res.empty() ? test_server::stream_result() : r.res.back();
                    check(r.n_restored == n_state && rc.ok && rc.toks.size() == 1 && rc.n_cache == n_state,
                            string_format("restore: %s, no draft, own slot file: restored and C reuses its %d tokens (restore %d%s%s, n_cache %d)", lay, n_state,
                                r.n_restored, r.err_restore.empty() ? "" : ": ", r.err_restore.c_str(), rc.n_cache));
                }

                // its own file with a draft section of version 2 after it
                {
                    auto data = file_bytes(xn.slot_path);
                    append_draft_section(data, 2, {}, {}, 0);
                    const std::string path_bad = case_file(string_format("restore-%s-no-draft-x-with-a-draft-section-of-version-2.slot", lid.c_str()));
                    bool written = false;
                    if (FILE * f = fopen(path_bad.c_str(), "wb")) {
                        written = fwrite(data.data(), 1, data.size(), f) == data.size();
                        written = fclose(f) == 0 && written;
                    }
                    const auto r = run_seq(pn, { { 0, pcn, fx.data_c } }, string_format("restore: %s, no draft, own slot file with a draft section of version 2", lay).c_str(),
                            path_bad);
                    const auto & rc = r.res.empty() ? test_server::stream_result() : r.res.back();
                    const std::string err = "Unable to restore slot: the draft state section of the slot save file is invalid";
                    check(written && r.n_restored == -1 && r.err_restore == err && rc.ok && rc.n_cache == 0,
                            string_format("restore: %s, no draft, own slot file with a draft section of version 2: the restore fails with \"%s\" and C starts at 0 "
                                "(restore %d%s%s, n_cache %d)", lay, err.c_str(), r.n_restored, r.err_restore.empty() ? "" : ": ", r.err_restore.c_str(), rc.n_cache));
                }
            }

            // A replay layout mismatch fails in the library. With matching layouts the server must reject the extra draft state.
            {
                take_state_load_errs();
                const auto r = run_seq(pn, { { 0, pc, fx.data_c } }, string_format("restore: %s, no draft, slot file of X with a draft state", lay).c_str(), rx.slot_path);
                const auto errs = take_state_load_errs();
                const auto & rc = r.res.empty() ? test_server::stream_result() : r.res.back();
                const int src_replay = target_replay_flag(rx.sf.tgt);
                const int dst_replay = target_replay_flag(xn.sf.tgt);
                const std::string why = "the recurrent state was written with rs_replay on, this context has rs_replay off";
                const bool expected_lines = src_replay == 1 ? errs.size() == 1 && errs[0] == why : errs.empty();
                const std::string err = src_replay == 1
                    ? "Unable to restore slot: No available space in KV cache or invalid slot save file"
                    : "Unable to restore slot: the draft state of the slot save file does not fit this server";
                std::string seen;
                for (const auto & e : errs) {
                    seen += (seen.empty() ? "" : " | ") + e;
                }
                check(xn_ok && src_replay >= 0 && dst_replay == 0 && rx.sf.has_draft && !rx.sf.dft.empty() && !rx.sf.spec.empty() &&
                        expected_lines && r.n_restored == -1 && r.err_restore == err && rc.ok && rc.n_cache == 0,
                        string_format("restore: %s, no draft, slot file of X with a draft state: rs_replay %d to %d, the restore fails with "
                            "\"%s\" and C starts at 0 (library lines: %s; restore %d%s%s, n_cache %d)", lay, src_replay, dst_replay, err.c_str(), seen.empty() ? "none" : seen.c_str(),
                            r.n_restored, r.err_restore.empty() ? "" : ": ", r.err_restore.c_str(), rc.n_cache));
            }
        }
    }

    if (xslot_only) {
        return;
    }

    // --sched-invariant on qwen4exp: the only draft model is the MTP draft, whose rows end where the target rows end (the rule of the
    // restore above); a draft model without the MTP type, or another draft type (EAGLE3 defers its last row), is refused at start with
    // its reason (the target model loads first, its architecture decides). Another architecture (the model of the environment variable
    // LLAMA_TEST_SCHED_OTHER_MODEL, qwen35moe in CTest) takes a draft model under the switch: the server starts and refuses to restore a
    // slot file (the draft section has the rules of the MTP draft), without the switch the file is restored. The draft model is draft-simple
    // with n-max 0: it drafts nothing, so the switch starts it on a target memory that removes only whole sequences (draft-simple asks for no
    // recurrent-state snapshots), and it is still a draft model other than the MTP draft
    {
        // the server of pp: whether it started, and whether its log has the line want; a started server runs a request before it is
        // stopped, so that its loop runs
        auto start_line = [](const common_params & pp, const std::string & name, const std::string & want, int * n_vocab = nullptr) {
            server_trace trace(string_format("restore-start-%s", name.c_str()));
            bool started = false;
            {
                test_server srv;
                started = srv.start(pp);
                if (started) {
                    const int n = llama_vocab_n_tokens(srv.vocab);
                    if (n_vocab) {
                        *n_vocab = n;
                    }
                    auto rd = srv.post(0, make_tokens(4, 140, n), data_prompt);
                    srv.note_end(test_server::wait(*rd));
                }
                srv.stop();
            }
            const auto lines = trace.finish();
            const bool line = std::any_of(lines.begin(), lines.end(), [&](const std::string & l) { return l.find(want) != std::string::npos; });
            return std::make_pair(started, line);
        };

        // the model file has MTP layers: without the MTP type the target loads them only with load_mtp
        common_params pm = restore_params(params_in, false);
        pm.load_mtp                        = true;
        pm.speculative.types               = { COMMON_SPECULATIVE_TYPE_NONE };
        pm.speculative.draft.mparams.path  = params_in.model.path;
        common_params pe = restore_params(params_in, false);
        pe.load_mtp                        = true;
        pe.speculative.types               = { COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3 };
        for (const auto & [name, pp, what] : { std::make_tuple("a draft model", pm, "a draft model"), std::make_tuple("EAGLE3", pe, "draft-eagle3") }) {
            const std::string want = string_format("--sched-invariant: speculative decoding with %s is not supported for qwen4exp, its only draft model is the MTP "
                    "draft (draft-mtp)", what);
            const auto res = start_line(pp, string_format("%s on qwen4exp", name), want);
            check(pp.sched_invariant && !res.first && res.second, string_format("restore: the switch with %s on qwen4exp: the server does not start, \"%s\" (started %d, "
                        "line %d)", name, want.c_str(), (int) res.first, (int) res.second));
        }

        const char * other = getenv("LLAMA_TEST_SCHED_OTHER_MODEL");
        common_params po = restore_params(params_in, false);
        po.model.path                      = other ? other : "";
        po.load_mtp                        = true;
        po.speculative.types               = { COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE };
        po.speculative.draft.mparams.path  = po.model.path;
        po.speculative.draft.n_max         = 0;
        const std::string name_o = string_format("another architecture (%s)", other ? other : "LLAMA_TEST_SCHED_OTHER_MODEL is not set");
        int n_vocab_o = 0;
        const auto res_o = other ? start_line(po, "draft-simple on another architecture", "--sched-invariant: speculative decoding with", &n_vocab_o) :
            std::make_pair(false, false);
        check(po.sched_invariant && res_o.first && !res_o.second && n_vocab_o > 0, string_format("restore: the switch with draft-simple (n-max 0) on %s: the server starts, no refusal "
                    "line (started %d, line %d)", name_o.c_str(), (int) res_o.first, (int) res_o.second));

        // the loaded architecture decides, not the label in the file: a qwen4exp file labelled otherwise and loaded as qwen4exp through
        // --override-kv general.architecture is refused (EAGLE3 without a draft model file: a server that does not refuse it starts without
        // speculative decoding); a file of another architecture labelled qwen4exp and loaded as its own starts
        {
            const std::string f4 = case_file("relabel-qwen4exp-as-qwen4exp-relabelled.gguf");
            const bool ok4 = relabel_arch(params_in.model.path, f4, "qwen4exp-relabelled");
            common_params pr = pe;
            pr.model.path = f4;
            override_arch(pr, "qwen4exp");
            const std::string want = "--sched-invariant: speculative decoding with draft-eagle3 is not supported for qwen4exp, its only draft model is the MTP "
                    "draft (draft-mtp)";
            const auto res = ok4 ? start_line(pr, "EAGLE3 on qwen4exp labelled qwen4exp-relabelled", want) : std::make_pair(true, false);
            check(ok4 && !res.first && res.second, string_format("restore: the switch with EAGLE3 on a qwen4exp file labelled qwen4exp-relabelled, loaded as "
                        "qwen4exp (--override-kv general.architecture=str:qwen4exp): the server does not start, \"%s\" (copy %d, started %d, line %d)", want.c_str(),
                        (int) ok4, (int) res.first, (int) res.second));
            std::remove(f4.c_str());

            const std::string fo = case_file("relabel-other-as-qwen4exp.gguf");
            const bool oko = other && relabel_arch(other, fo, "qwen4exp");
            char arch_o[64] = "";
            if (oko) {
                gguf_context * g = gguf_init_from_file(other, { /*.no_alloc =*/ true, /*.ctx =*/ nullptr });
                if (g) {
                    const int64_t k = gguf_find_key(g, "general.architecture");
                    snprintf(arch_o, sizeof(arch_o), "%s", k >= 0 && gguf_get_kv_type(g, k) == GGUF_TYPE_STRING ? gguf_get_val_str(g, k) : "");
                    gguf_free(g);
                }
            }
            common_params pr_o = po;
            pr_o.model.path = fo;
            override_arch(pr_o, arch_o);
            int n_vocab_r = 0;
            const auto res_r = oko && arch_o[0] ? start_line(pr_o, "draft-simple on another architecture labelled qwen4exp", "--sched-invariant: speculative decoding with",
                    &n_vocab_r) : std::make_pair(false, false);
            check(oko && arch_o[0] && res_r.first && !res_r.second && n_vocab_r > 0, string_format("restore: the switch with draft-simple (n-max 0) on %s labelled qwen4exp, loaded "
                        "as %s (--override-kv general.architecture=str:%s): the server starts, no refusal line (copy %d, started %d, line %d)", name_o.c_str(), arch_o,
                        arch_o, (int) oko, (int) res_r.first, (int) res_r.second));
            std::remove(fo.c_str());
        }

        // the decision keys are read under the loaded architecture, as the loader reads the other keys; keys only under a file label that
        // differs from it refuse the model with a reason. Each arm: a copy of the qwen4exp model with its label, its keys and a "systemone"
        // template, then common_init_from_params() and the decision setup of the server (no server). lev and nimble need no other key.
        // A labels array counts as a decision key under the label, but not as a decision type under the loaded architecture; a label of
        // 300 characters is read in full; an unknown type under the loaded architecture has its own reason. The check reads the keys of the
        // file that was loaded: in the swap arms another copy replaces the file at its path while the model loads (first progress call).
        {
            struct dec_arm {
                std::string name;
                std::string label;
                std::vector<std::pair<std::string, std::string>> kv;
                std::vector<std::pair<std::string, std::vector<std::string>>> arr;
                bool refused;
                common_decision_type type;
                std::string tail = " and has no decision type under \"qwen4exp.decision.\": they would be ignored";
                bool swap = false;
                std::vector<std::pair<std::string, std::string>> swap_kv = {};
            };
            const std::string rl = "qwen4exp-relabelled";
            const std::string ll = "qwen4exp-" + std::string(291, 'x');
            const std::vector<dec_arm> arms = {
                { "label qwen4exp, lev under qwen4exp", "qwen4exp", { { "qwen4exp.decision.type", "lev" } }, {}, false, COMMON_DECISION_TYPE_LEV },
                { "label " + rl + ", lev under qwen4exp", rl, { { "qwen4exp.decision.type", "lev" } }, {}, false, COMMON_DECISION_TYPE_LEV },
                { "label " + rl + ", lev only under " + rl, rl, { { rl + ".decision.type", "lev" } }, {}, true, COMMON_DECISION_TYPE_NONE },
                { "label " + rl + ", lev under qwen4exp and nimble under " + rl, rl, { { "qwen4exp.decision.type", "lev" }, { rl + ".decision.type", "nimble" } },
                    {}, false, COMMON_DECISION_TYPE_LEV },
                { "label " + rl + ", no decision key", rl, {}, {}, false, COMMON_DECISION_TYPE_NONE },
                { "label " + rl + ", only a labels array under " + rl, rl, {}, { { rl + ".decision.labels", { "yes", "no" } } }, true, COMMON_DECISION_TYPE_NONE },
                { "label " + rl + ", lev under " + rl + " and a labels array under qwen4exp", rl, { { rl + ".decision.type", "lev" } },
                    { { "qwen4exp.decision.labels", { "yes", "no" } } }, true, COMMON_DECISION_TYPE_NONE },
                { "a label of 300 characters, lev only under it", ll, { { ll + ".decision.type", "lev" } }, {}, true, COMMON_DECISION_TYPE_NONE },
                { "label " + rl + ", lev under " + rl + " and the unknown type bogus under qwen4exp", rl,
                    { { rl + ".decision.type", "lev" }, { "qwen4exp.decision.type", "bogus" } }, {}, true, COMMON_DECISION_TYPE_NONE,
                    " and its decision type \"qwen4exp.decision.type\" = \"bogus\" is not a known type" },
                { "label " + rl + ", lev only under " + rl + ", the file at its path replaced during the load by one without decision keys", rl,
                    { { rl + ".decision.type", "lev" } }, {}, true, COMMON_DECISION_TYPE_NONE,
                    " and has no decision type under \"qwen4exp.decision.\": they would be ignored", true, {} },
                { "label " + rl + ", no decision key, the file at its path replaced during the load by one with lev only under " + rl, rl, {}, {}, false,
                    COMMON_DECISION_TYPE_NONE, "", true, { { rl + ".decision.type", "lev" } } },
            };
            // replaces the file at its path once, at the first progress call of the load
            struct swap_state {
                std::string from;
                std::string to;
                bool done = false;
                bool ok   = false;
            };
            for (const auto & arm : arms) {
                const std::string head = "the decision keys of the model are under \"" + arm.label + ".decision.\", the label in the file, but it is loaded as "
                        "qwen4exp (--override-kv general.architecture)";
                const std::string want = head + arm.tail;
                const std::string fd = case_file("relabel-decision.gguf");
                auto kv = arm.kv;
                kv.push_back({ "tokenizer.chat_template.systemone", "decision" });
                bool ok = relabel_arch(params_in.model.path, fd, arm.label, kv, arm.arr);

                swap_state sw;
                if (arm.swap) {
                    sw.from = case_file("relabel-decision-swap.gguf");
                    sw.to   = fd;
                    auto kv_swap = arm.swap_kv;
                    kv_swap.push_back({ "tokenizer.chat_template.systemone", "decision" });
                    ok = ok && relabel_arch(params_in.model.path, sw.from, arm.label, kv_swap);
                }

                common_params pd = restore_params(params_in, false);
                pd.model.path       = fd;
                pd.load_mtp         = true;
                pd.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE };
                if (arm.label != "qwen4exp") {
                    override_arch(pd, "qwen4exp");
                }
                if (arm.swap) {
                    // the fit would open the file at the path before the load
                    pd.fit_params = false;
                    pd.load_progress_callback = [](float, void * ud) {
                        auto * st = static_cast<swap_state *>(ud);
                        if (!st->done) {
                            st->done = true;
                            st->ok   = std::rename(st->from.c_str(), st->to.c_str()) == 0;
                        }
                        return true;
                    };
                    pd.load_progress_callback_user_data = &sw;
                }

                bool has_model = false;
                bool has_ctx   = false;
                common_decision_type type_model = COMMON_DECISION_TYPE_UNKNOWN;
                common_decision_type type_setup = COMMON_DECISION_TYPE_UNKNOWN;
                std::string err;
                std::vector<std::string> lines;
                if (ok) {
                    server_trace trace("decision-" + arm.name);
                    {
                        auto init = common_init_from_params(pd);
                        has_model = init->model() != nullptr;
                        has_ctx   = init->context() != nullptr;
                        if (has_ctx) {
                            type_model = common_get_decision_type(init->model());
                            server_decision_context dc;
                            try {
                                dc.init(init->model());
                                type_setup = dc.type;
                            } catch (const std::exception & e) {
                                err = e.what();
                            }
                        }
                    }
                    lines = trace.finish();
                }
                std::remove(fd.c_str());
                if (arm.swap && !sw.ok) {
                    std::remove(sw.from.c_str());
                }
                const bool line     = std::any_of(lines.begin(), lines.end(), [&](const std::string & l) { return l.find(want) != std::string::npos; });
                const bool line_any = std::any_of(lines.begin(), lines.end(), [&](const std::string & l) { return l.find(head) != std::string::npos; });
                const bool swapped  = !arm.swap || (sw.done && sw.ok);
                const bool pass = ok && swapped && has_model &&
                    (arm.refused ? !has_ctx && line : has_ctx && !line_any && type_model == arm.type && type_setup == arm.type && err.empty());
                check(pass, string_format("restore: decision keys, %s%s: %s (copy %d, swap %d, model %d, context %d, reason line %d / any %d, type %d / setup %d, "
                            "want %d%s%s)", arm.name.c_str(), arm.label == "qwen4exp" ? "" : ", loaded as qwen4exp",
                            arm.refused ? "refused with the reason" : "loads, type as wanted", (int) ok, arm.swap ? (int) (sw.done && sw.ok) : -1, (int) has_model,
                            (int) has_ctx, (int) line, (int) line_any, (int) type_model, (int) type_setup, (int) arm.type, err.empty() ? "" : ", setup: ", err.c_str()));
            }
        }

        // X2 (30 tokens) leaves 31 tokens and a slot file with a draft section; C2 is those 31 tokens and one more
        const int n_x2 = 30;
        const llama_tokens px2 = n_vocab_o > 0 ? make_tokens(n_x2, 141, n_vocab_o) : llama_tokens();
        const auto rx2 = run_seq(po, { { 0, px2, fx.data_x } }, "restore: another architecture, draft-simple, X2", "", 0);
        const bool x2_ok = all_completed(rx2, 1) && rx2.res[0].toks.size() == 2 && rx2.sf.ok && rx2.sf.tokens.size() == (size_t) n_x2 + 1 && rx2.sf.has_draft;
        check(x2_ok, string_format("restore: the switch with draft-simple (n-max 0) on %s: X2 completes, its slot file holds 31 tokens and a draft section (%zu tokens, draft "
                    "section %d)", name_o.c_str(), rx2.sf.tokens.size(), (int) rx2.sf.has_draft));
        llama_tokens pc2 = px2;
        if (x2_ok) {
            pc2.push_back(rx2.res[0].toks[0].tok);
            pc2.push_back(make_tokens(1, 142, n_vocab_o)[0]);
        }
        const int n2 = n_x2 + 1;
        {
            const auto r = run_seq(po, { { 0, pc2, fx.data_c } }, "restore: another architecture, draft-simple, own slot file", x2_ok ? rx2.slot_path : "");
            const auto & rc = r.res.empty() ? test_server::stream_result() : r.res.back();
            const std::string err = "Unable to restore slot: --sched-invariant restores a slot file only with the MTP draft or without a draft model, not with draft-simple";
            check(x2_ok && r.n_restored == -1 && r.err_restore == err && rc.ok && rc.n_cache == 0,
                    string_format("restore: the switch with draft-simple (n-max 0) on %s, its own slot file: the restore fails with \"%s\" and C2 starts at 0 (restore %d%s%s, "
                        "n_cache %d)", name_o.c_str(), err.c_str(), r.n_restored, r.err_restore.empty() ? "" : ": ", r.err_restore.c_str(), rc.n_cache));
        }
        {
            common_params po_off = po;
            po_off.sched_invariant = false;
            const auto r = run_seq(po_off, { { 0, pc2, fx.data_c } }, "restore: another architecture, draft-simple, switch off, own slot file", x2_ok ? rx2.slot_path : "");
            const auto & rc = r.res.empty() ? test_server::stream_result() : r.res.back();
            check(x2_ok && r.n_restored == n2 && rc.ok && rc.n_cache == n2,
                    string_format("restore: switch off, draft-simple (n-max 0) on %s, its own slot file: restored and C2 reuses its %d tokens (restore %d%s%s, n_cache %d)",
                        name_o.c_str(), n2, r.n_restored, r.err_restore.empty() ? "" : ": ", r.err_restore.c_str(), rc.n_cache));
        }
    }
}

// units: the rules of the scheduler as functions, without a server
static void run_units() {
    {
        common_params p;
        p.sampling.backend_sampling = false;
        check(p.sched_piece == 0 && server_sched_invariant_start_error(p).empty(), "units: no explicit piece by default");
        common_params mod = p;
        mod.n_parallel = 2;
        mod.speculative.types = { COMMON_SPECULATIVE_TYPE_NGRAM_MOD };
        mod.sched_invariant = false;
        check(server_sched_invariant_start_error(mod).empty(), "units: ordinary scheduling allows ngram-mod");
        mod.sched_invariant = true;
        check(server_sched_invariant_start_error(mod).find("ngram-mod") != std::string::npos, "units: invariant scheduling rejects shared ngram-mod");
        mod.speculative.types.insert(mod.speculative.types.begin(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP);
        check(server_sched_invariant_start_error(mod).find("ngram-mod") != std::string::npos, "units: invariant scheduling rejects ngram-mod even after another drafter");
        mod.speculative.types.back() = COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE;
        check(server_sched_invariant_start_error(mod).empty(), "units: invariant scheduling allows draft-mtp with ngram-simple");
        common_params small = p;
        small.sched_invariant = true;
        small.n_parallel = 2;
        small.n_batch = 1;
        check(server_sched_invariant_start_error(small).find("--batch-size") != std::string::npos, "units: reject fewer rows than slots before creating the context");
        p.sched_invariant = true;
        p.sched_piece = 1024;
        p.n_batch = p.n_ubatch = 2048;
        p.n_parallel = 1;
        p.kv_unified = true;
        p.cache_type_k = p.cache_type_v = GGML_TYPE_Q8_0;
        p.speculative.draft.n_ubatch = p.sched_piece;
        p.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE, COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        check(server_sched_invariant_start_error(p).empty(), "units: one MTP draft with the CLI's initial none");
        auto refused = [&](auto change) {
            common_params bad = p;
            change(bad);
            return server_sched_invariant_start_error(bad).find("--sched-piece") != std::string::npos;
        };
        check(refused([](auto & x) { x.sched_invariant = false; }), "units: a piece needs invariant scheduling");
        for (int n : { 2, 4 }) {
            common_params multi = p;
            multi.n_parallel = n;
            check(server_sched_invariant_start_error(multi).empty(), "units: paired prefill with " + std::to_string(n) + " slots");
        }
        check(refused([](auto & x) { x.kv_unified = false; }), "units: no pairing with separate KV streams");
        check(refused([](auto & x) { x.n_ubatch = 1024; }), "units: pairing cannot exceed the physical limit");
        check(refused([](auto & x) { x.n_batch = 4096; }), "units: a logical call must hold at most one pair");
        check(refused([](auto & x) { x.sched_piece = INT_MAX; }), "units: no overflow comparing two pieces with the batch");
        check(refused([](auto & x) { x.speculative.draft.n_ubatch = 0; }), "units: do not let the draft inherit the wide target limit");
        check(refused([](auto & x) { x.speculative.types.clear(); }), "units: a piece needs a draft");
        check(refused([](auto & x) { x.speculative.types.push_back(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE); }), "units: no mixed drafters");
        check(refused([](auto & x) { x.speculative.draft.mparams.path = "other.gguf"; }), "units: no external draft");
        check(refused([](auto & x) { x.embedding = true; }), "units: no pairing for embeddings");
        check(refused([](auto & x) { x.mmproj.path = "projector.gguf"; }), "units: no pairing for multimodal inputs");
        check(refused([](auto & x) { x.lora_adapters.emplace_back(); }), "units: no pairing with adapters");
        check(refused([](auto & x) { x.cache_type_v = GGML_TYPE_F16; }), "units: no pairing for a different KV type");

        // A previous context using 2048 must not pin the default offsets of a later 1024-piece context.
        check(server_checkpoint_cut(2048, 2048, 2048, {}) && !server_checkpoint_cut(2048, p.sched_piece, 2048, {}) &&
              server_checkpoint_cut(1028, p.sched_piece, 2048, {}) && server_checkpoint_cut(4, p.sched_piece, 2048, {}),
              "units: default checkpoints follow each context's logical piece");
        check(server_checkpoint_cut(3000, p.sched_piece, 2048, { 3000, 4 }) && !server_checkpoint_cut(1028, p.sched_piece, 2048, { 3000, 4 }),
              "units: explicit checkpoint offsets replace the defaults and can exceed the batch");
        struct row { int id_slot; bool is_prompt; };
        std::vector<row> prompt(1025, { 0, true });
        check(server_sched_call_size(prompt, 0, p.sched_piece, 4) == 1024 && server_sched_call_size(prompt, 1024, p.sched_piece, 4) == 1,
              "units: the rollback tail after a full piece keeps its own call");
        prompt.resize(2048, { 0, true });
        check(server_sched_call_size(prompt, 0, p.sched_piece, 4) == 2048, "units: two complete pieces remain a single call");
        std::fill(prompt.begin(), prompt.end(), row{ 3, true });
        prompt.insert(prompt.begin(), row{ 1, false });
        check(server_sched_call_size(prompt, 0, p.sched_piece, 4) == 1 && server_sched_call_size(prompt, 1, p.sched_piece, 4) == 2048,
              "units: generation in another slot leaves the prompt pair in its own call");
        std::fill(prompt.begin() + 1025, prompt.end(), row{ 2, true });
        check(server_sched_call_size(prompt, 1, p.sched_piece, 4) == 1024 && server_sched_call_size(prompt, 1025, p.sched_piece, 4) == 1024,
              "units: pieces from different slots stay in separate calls");
    }
#if !defined(_WIN32)
    // a draft file without "<arch>.block_count", or with it as a string: its speculative type is not detected and the process goes on. The
    // call runs in a child process (the log worker is paused first, so the child holds no lock of it; its log lines are dropped): the code
    // before stopped in gguf_get_val_u32(). The file name holds the pid of this process
    for (const bool as_str : { false, true }) {
        const std::string f = case_file(string_format("spec-types-%d-%s.gguf", (int) getpid(), as_str ? "block-count-str" : "no-block-count"));
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "llama");
        if (as_str) {
            gguf_set_val_str(g, "llama.block_count", "4");
        }
        const bool ok = gguf_write_to_file(g, f.c_str(), false);
        gguf_free(g);

        common_log_pause(common_log_main());
        fflush(stdout);
        fflush(stderr);
        const pid_t pid = ok ? fork() : -1;
        if (pid == 0) {
            alarm(30);
            _exit(common_speculative_types_from_gguf(f).empty() ? 0 : 3);
        }
        int   status = -1;
        pid_t w      = -1;
        do {
            w = pid > 0 ? waitpid(pid, &status, 0) : -1;
        } while (w < 0 && pid > 0 && errno == EINTR);
        common_log_resume(common_log_main());
        std::remove(f.c_str());
        const bool exited   = w == pid && WIFEXITED(status);
        const int  signaled = w == pid && WIFSIGNALED(status) ? WTERMSIG(status) : 0;
        check(ok && exited && WEXITSTATUS(status) == 0, string_format("units: the speculative type of a draft file %s: none, the process goes on (file %d, "
                    "exit %d, signal %d)", as_str ? "with llama.block_count as a string" : "without llama.block_count", (int) ok,
                    exited ? WEXITSTATUS(status) : -1, signaled));
    }
#endif

    // same_kv_rows(): each of the positions 0..n-1 once on both sides, the same row header; idx_aligned(): the indexer cells come in the
    // order of the attention cells
    {
        auto sec = [](const std::vector<llama_pos> & pos, uint32_t n_rot_k) {
            kv_section k;
            k.n_cells = { (uint32_t) pos.size() };
            k.n_rot_k = n_rot_k;
            k.k.resize(1);
            k.k[0].type = GGML_TYPE_F32;
            for (const llama_pos p : pos) {
                kv_section::cell c;
                c.pos = p;
                c.seq = { 0 };
                k.cells.push_back(c);
                k.k[0].rows.push_back(std::vector<uint8_t>(4, (uint8_t) p));
            }
            return k;
        };
        std::string d;
        check(same_kv_rows(sec({ 0, 1, 2, 3 }, 0), sec({ 3, 2, 1, 0 }, 0), 0, 0, 4, d), "units: rows by position: the same rows in another cell order are equal");
        check(!same_kv_rows(sec({ 0, 1, 3 }, 0), sec({ 3, 1, 0 }, 0), 0, 0, 4, d), "units: rows by position: a position that both sides lack is not equal");
        check(!same_kv_rows(sec({ 0, 1, 2, 3, 4 }, 0), sec({ 0, 1, 2, 3, 4 }, 0), 0, 0, 4, d), "units: rows by position: a position past the state on both sides is not equal");
        check(!same_kv_rows(sec({ 0, 1, 2, 3 }, 0), sec({ 0, 1, 2, 3 }, 1), 0, 0, 4, d), "units: rows by position: another row header (n_rot_k) is not equal");
        check(idx_aligned(sec({ 2, 0, 1 }, 0), sec({ 2, 0, 1 }, 0)) && !idx_aligned(sec({ 2, 0, 1 }, 0), sec({ 0, 2, 1 }, 0)),
                "units: the indexer cells in the order of the attention cells are aligned, in another order they are not");
    }

    // same_ckpt_blob(): the producer word is compared only in the host form (the magic on both sides); an empty blob is never equal
    {
        auto blob = [](uint32_t magic, uint32_t src, uint8_t fill) {
            std::vector<uint8_t> b(24, fill);
            memcpy(b.data(), &magic, 4);
            memcpy(b.data() + 4, &src, 4);
            return b;
        };
        const uint32_t m = state_seq_io_magic;
        const uint32_t o = 0x12345678;
        bool host = false;
        const bool h_ok = same_ckpt_blob(blob(m, 1, 7), blob(m, 0, 7), 1, 0, host) && host;
        check(h_ok && !same_ckpt_blob(blob(m, 1, 7), blob(m, 0, 7), 0, 0, host) && !same_ckpt_blob(blob(m, 1, 7), blob(m, 0, 8), 1, 0, host),
                "units: checkpoint blob: in the host form the producer words are compared, then the other bytes");
        const bool u_raw = !same_ckpt_blob(blob(o, 1, 7), blob(o, 0, 7), 1, 0, host) && !host && same_ckpt_blob(blob(o, 1, 7), blob(o, 1, 7), 1, 0, host) && !host;
        check(u_raw, "units: checkpoint blob: another magic on both sides is compared byte by byte");
        check(!same_ckpt_blob(blob(m, 1, 7), blob(o, 0, 7), 1, 0, host) && !host, "units: checkpoint blob: the magic on one side only is compared byte by byte");
        check(!same_ckpt_blob({}, {}, 0, 0, host) && !same_ckpt_blob(blob(m, 0, 7), {}, 0, 0, host), "units: checkpoint blob: an empty blob is never equal");
        std::vector<uint8_t> longer = blob(m, 0, 7);
        longer.push_back(7);
        check(!same_ckpt_blob(blob(m, 1, 7), longer, 1, 0, host), "units: checkpoint blob: blobs of other sizes are not equal");
    }
#if !defined(_WIN32)
    // create_new_file(): the result file of a reference process is a new file, an existing one is never taken
    {
        const std::string path = case_file(string_format("units-new-file-%d.tmp", (int) getpid()));
        std::remove(path.c_str());
        const bool first  = create_new_file(path);
        const bool second = create_new_file(path);
        check(first && !second && std::remove(path.c_str()) == 0, "units: a result file is created once, the second create of the same name fails");
    }
#endif

    // server_user_cut(): the first and the last user message break; another one only more than min step after the previous break
    {
        common_chat_msg_spans spans;
        spans.add(COMMON_CHAT_ROLE_SYSTEM, 0, 10);
        spans.add(COMMON_CHAT_ROLE_USER, 10, 10);
        spans.add(COMMON_CHAT_ROLE_USER, 20, 10);
        spans.add(COMMON_CHAT_ROLE_USER, 31, 10);
        spans.add(COMMON_CHAT_ROLE_USER, 50, 10);

        check(server_user_cut(spans, 10, 5) && server_user_cut(spans, 50, INT_MAX), "units: user cut: the first and the last user message break");
        check(!server_user_cut(spans, 20, 10) && server_user_cut(spans, 20, 9), "units: user cut: 10 tokens after the previous break, min step 10 does not break, 9 does");
        check(server_user_cut(spans, 31, 10) && !server_user_cut(spans, 31, 21), "units: user cut: 31 breaks after 10 with min step 10 (20 does not break), not with min step 21");
        check(!server_user_cut(spans, 15, 1) && !server_user_cut(spans, 0, 1), "units: user cut: a position that does not start a user message does not break");
        // prev + min step overflows int32 for prev 10 and min step INT_MAX
        check(!server_user_cut(spans, 20, INT_MAX) && !server_user_cut(spans, 31, INT_MAX), "units: user cut: min step INT_MAX: no break between the first and the last user message");
        check(!server_user_cut(spans, 31, INT_MAX - 5), "units: user cut: min step INT_MAX - 5: no break at 31");
    }
    {
        // the recurrent section with and without its format word: the offset of the cell count (one cell at 80, then its data)
        auto sec = [](uint32_t word) {
            std::vector<uint8_t> v(4, 0xee); // bytes before the section
            auto put = [&v](uint32_t x) { v.insert(v.end(), (const uint8_t *) &x, (const uint8_t *) &x + 4); };
            if (word != 0) {
                put(word);
            }
            put(1);
            put(80);
            put(0);
            return v;
        };
        size_t o = 0;
        const auto s0 = sec(0), s1 = sec(0x52530101u), s2 = sec(0x52530100u), s3 = sec(0x52530201u), s4 = sec(0x52530103u);
        const bool ok0 = recr_count_at(s0, 4, s0.size(), o) && o == 4;
        const bool ok1 = recr_count_at(s1, 4, s1.size(), o) && o == 8;
        const bool ok2 = recr_count_at(s2, 4, s2.size(), o) && o == 8;
        check(ok0 && ok1 && ok2, "units: the recurrent section: the cell count after the format word (version 1, with and without rs_pend), or first (old form)");
        check(!recr_count_at(s3, 4, s3.size(), o) && !recr_count_at(s4, 4, s4.size(), o),
                "units: the recurrent section: a format word of another version or with other flags is refused");
        check(!recr_count_at(s1, 4, 12, o), "units: the recurrent section: a format word without a whole cell after it is refused");
    }
}


// gen: four slots generate in the same steps
static void run_gen(const common_params & params_in) {
    common_params params = base_params(params_in);
    params.n_parallel = 4;
    params.n_ctx      = 512;

    const int n_prompt = 24;
    auto data_n = [](int n) {
        return json { { "n_predict", n }, { "temperature", 0.0 }, { "cache_prompt", false }, { "ignore_eos", true }, { "return_tokens", true } };
    };

    // B alone, in a server of its own
    llama_tokens tok_alone;
    {
        test_server srv;
        if (!srv.start(params)) {
            check(false, "gen: the server context loads the model");
            return;
        }
        auto rd = srv.post(1, make_tokens(n_prompt, 16, llama_vocab_n_tokens(srv.vocab)), data_n(40));
        const auto r = test_server::wait(*rd);
        check(r.ok, "gen: B alone");
        tok_alone = r.tokens;
        srv.stop();
    }

    test_server srv;
    if (!srv.start(params)) {
        check(false, "gen: the server context loads the model");
        return;
    }
    const int n_vocab = llama_vocab_n_tokens(srv.vocab);

    take_records();
    std::vector<std::unique_ptr<server_response_reader>> rds;
    const int n_predict[4] = { 24, 40, 32, 48 };
    for (int s = 0; s < 4; s++) {
        rds.push_back(srv.post(s, make_tokens(n_prompt, 15 + s, n_vocab), data_n(n_predict[s])));
    }
    test_server::result res[4];
    for (int s = 0; s < 4; s++) {
        res[s] = test_server::wait(*rds[s]);
        check(res[s].ok, string_format("gen: slot %d (n_predict %d) ends without an error", s, n_predict[s]) + (res[s].ok ? std::string() : ": " + res[s].err));
    }
    const auto recs = take_records();

    // every call: its ubatches up to the next call; a ubatch with rows of several sequences, or ubatches whose rows are not the rows of the
    // call grouped by sequence in the order of the call, count as bad
    int n_calls_multi[2] = { 0, 0 };
    int n_ub[2]          = { 0, 0 };
    int n_ub_multi[2]    = { 0, 0 };
    int n_calls_bad      = 0;
    for (size_t i = 0; i < recs.size(); ) {
        if (!recs[i].input) {
            i++;
            continue;
        }
        const auto & call = recs[i];
        size_t j = i + 1;
        std::vector<ub_row> rows;
        for (; j < recs.size() && !recs[j].input; j++) {
            std::vector<int> seqs;
            for (const auto & r : recs[j].rows) {
                if (std::find(seqs.begin(), seqs.end(), r.seq) == seqs.end()) {
                    seqs.push_back(r.seq);
                }
            }
            n_ub[call.draft]++;
            n_ub_multi[call.draft] += seqs.size() > 1;
            rows.insert(rows.end(), recs[j].rows.begin(), recs[j].rows.end());
        }
        std::vector<int> seqs;
        for (const auto & r : call.rows) {
            if (std::find(seqs.begin(), seqs.end(), r.seq) == seqs.end()) {
                seqs.push_back(r.seq);
            }
        }
        bool gen = false;
        for (const auto & r : call.rows) {
            gen |= r.pos >= n_prompt;
        }
        if (gen && seqs.size() > 1) {
            n_calls_multi[call.draft]++;
            std::vector<ub_row> grouped;
            for (int s : seqs) {
                for (const auto & r : call.rows) {
                    if (r.seq == s) {
                        grouped.push_back(r);
                    }
                }
            }
            const bool same = grouped.size() == rows.size() && std::equal(grouped.begin(), grouped.end(), rows.begin(),
                    [](const ub_row & a, const ub_row & b) { return a.seq == b.seq && a.pos == b.pos; });
            n_calls_bad += !same;
        }
        i = j;
    }
    printf("gen: target: %d calls with generated rows of several slots, %d of %d ubatches with several sequences\n", n_calls_multi[0], n_ub_multi[0], n_ub[0]);
    printf("gen: draft:  %d calls with generated rows of several slots, %d of %d ubatches with several sequences\n", n_calls_multi[1], n_ub_multi[1], n_ub[1]);
    check(n_calls_multi[0] > 0 && n_calls_multi[1] > 0, "gen: decode calls of the target and of the draft held the generated rows of several slots");
    check(n_ub_multi[0] == 0, "gen: every target ubatch holds the rows of one sequence");
    check(n_ub_multi[1] == 0, "gen: every draft ubatch holds the rows of one sequence");
    check(n_calls_bad == 0, "gen: the ubatches of a call hold its rows grouped by sequence, in the order of the call");
    check(res[1].ok && tok_alone.size() == 40 && res[1].tokens == tok_alone,
            string_format("gen: B generates the %zu tokens of B alone (got %zu)", tok_alone.size(), res[1].tokens.size()));

    srv.stop();
}

// abort-off: the abort callback of the target context stops the ubatch that gives B (seq 1) a row at g_ub_pos or later; it runs on the
// thread of the server, between the nodes of a target graph (the memory holds the rows of the ubatches applied so far)
static std::atomic<bool> g_ub_armed(false);
static std::atomic<int>  g_ub_fired(0);
static llama_context *   g_ub_ctx   = nullptr;
static llama_pos         g_ub_pos   = 0;
static llama_pos         g_ub_pos_a = -1; // the last position of A (seq 0) in the memory when it fired

static bool abort_ub(void * /*data*/) {
    if (!g_ub_armed) {
        return false;
    }
    llama_memory_t mem = llama_get_memory(g_ub_ctx);
    if (llama_memory_seq_pos_max(mem, 1) < g_ub_pos) {
        return false;
    }
    g_ub_armed = false;
    g_ub_pos_a = llama_memory_seq_pos_max(mem, 0);
    g_ub_fired++;
    return true;
}

// fail-ub: the abort callback stops the ubatch of B in a call whose rows give B a position at g_ub_pos or later. The call is the last
// input batch logged (a call logs it before it splits and computes; the draft context computes its own calls between the target calls,
// on the same thread), and its ubatch of B runs once the memory holds the last row of B of the call: a ubatch is placed in the memory
// only after the graph of the ubatch before it returned. Until then a poll with the last row of A of the call in the memory is a poll of
// the graph of A's ubatch (polled after each node). On the thread of the server, under g_log_mutex
static size_t    g_ub_rec_arm = 0;        // the records logged when it was armed
static size_t    g_ub_call    = SIZE_MAX; // the record of the input batch of the call it watches, then of the call it stopped
static int       g_ub_polls_a = 0;        // the polls of that call while its ubatch of A ran
static llama_pos g_ub_pos_b   = -1;       // the last position of B (seq 1) in the memory when it fired
static llama_pos g_ub_pos_c   = -1;       // the last position of C (seq 2) in the memory when it fired

static bool abort_ub_b(void * /*data*/) {
    if (!g_ub_armed) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_log_mutex);
    size_t i_call = SIZE_MAX;
    for (size_t i = g_ubatches.size(); i-- > 0 && i_call == SIZE_MAX;) {
        i_call = g_ubatches[i].input ? i : SIZE_MAX;
    }
    if (i_call == SIZE_MAX || g_ubatches[i_call].draft) {
        return false;
    }
    llama_pos max_a = -1;
    llama_pos max_b = -1;
    for (const auto & r : g_ubatches[i_call].rows) {
        max_a = r.seq == 0 ? std::max(max_a, r.pos) : max_a;
        max_b = r.seq == 1 ? std::max(max_b, r.pos) : max_b;
    }
    if (i_call != g_ub_call) {
        g_ub_call    = i_call;
        g_ub_polls_a = 0;
    }
    llama_memory_t mem = llama_get_memory(g_ub_ctx);
    const llama_pos pa = llama_memory_seq_pos_max(mem, 0);
    const llama_pos pb = llama_memory_seq_pos_max(mem, 1);
    if (max_b < g_ub_pos || pb < max_b) {
        g_ub_polls_a += max_a >= 0 && pa >= max_a && pb < max_b;
        return false;
    }
    g_ub_armed = false;
    g_ub_pos_a = pa;
    g_ub_pos_b = pb;
    g_ub_pos_c = llama_memory_seq_pos_max(mem, 2);
    g_ub_fired++;
    return true;
}

static void run_fail_ub(const common_params & params_in) {
    common_params params = base_params(params_in);
    params.n_parallel = 3;
    params.n_ctx      = 512;

    auto data_n = [](int n, bool stream, bool cache) {
        return json { { "n_predict", n }, { "temperature", 0.0 }, { "cache_prompt", cache }, { "ignore_eos", true }, { "stream", stream },
            { "return_tokens", true } };
    };
    const int n_gen = 48;
    llama_tokens pa, pb, pc;
    llama_tokens tok_a, tok_b, tok_c;

    // each request alone, in a server of its own
    auto alone = [&](int slot, const llama_tokens & prompt, int n, llama_tokens & tokens) {
        test_server srv;
        if (!srv.start(params)) {
            return false;
        }
        auto rd = srv.post(slot, prompt, data_n(n, false, false));
        const auto r = test_server::wait(*rd);
        tokens = r.tokens;
        srv.stop();
        return r.ok && (int) tokens.size() == n;
    };
    {
        llama_model_params mparams = llama_model_default_params();
        mparams.vocab_only = true;
        llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mparams);
        if (model == nullptr) {
            check(false, "fail-ub: the vocabulary of the model loads");
            return;
        }
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        llama_model_free(model);
        pa = make_tokens(20, 21, n_vocab);
        pb = make_tokens(20, 22, n_vocab);
        pc = make_tokens(200, 23, n_vocab);
    }
    check(alone(0, pa, n_gen, tok_a) && alone(1, pb, n_gen, tok_b) && alone(2, pc, 16, tok_c), "fail-ub: A, B and C alone");

    g_ub_armed   = false;
    g_ub_fired   = 0;
    g_ub_call    = SIZE_MAX;
    g_ub_polls_a = 0;
    test_server srv;
    if (!srv.start(params, [](server_context & ctx) {
            g_ub_ctx = ctx.get_llama_context();
            llama_set_abort_callback(g_ub_ctx, abort_ub_b, nullptr);
        })) {
        check(false, "fail-ub: the server context loads the model");
        return;
    }
    take_records();
    auto rda = srv.post(0, pa, data_n(n_gen, true, false));
    auto rdb = srv.post(1, pb, data_n(n_gen, true, false));
    llama_tokens got_a, got_b;
    const bool started = test_server::read_tokens(*rda, 1, got_a) && test_server::read_tokens(*rdb, 4, got_b);
    check(started, "fail-ub: A and B generate");
    // a few steps later, while C prompts
    g_ub_pos = (llama_pos) pb.size() + 12;
    auto rdc = srv.post(2, pc, data_n(16, false, false));
    {
        std::lock_guard<std::mutex> lock(g_log_mutex);
        g_ub_rec_arm = g_ubatches.size();
        g_ub_armed   = true;
    }

    const auto ra = test_server::wait(*rda);
    const auto rb = test_server::wait(*rdb);
    const auto rc = test_server::wait(*rdc);
    got_a.insert(got_a.end(), ra.tokens.begin(), ra.tokens.end());
    got_b.insert(got_b.end(), rb.tokens.begin(), rb.tokens.end());
    const auto recs = take_records();
    printf("fail-ub: fired %d, A %s (%zu tokens), B %s (%zu tokens), C %s; A at pos %d, B at pos %d when it fired\n", g_ub_fired.load(),
            ra.ok ? "ok" : ra.err.c_str(), got_a.size(), rb.ok ? "ok" : rb.err.c_str(), got_b.size(), rc.ok ? "ok" : rc.err.c_str(), g_ub_pos_a,
            g_ub_pos_b);
    check(g_ub_fired == 1 && !g_ub_armed, "fail-ub: one target ubatch was aborted");

    // the failed call: the input batch of the call that the callback stopped (records since take_records() above), and its ubatches
    const int i_call = g_ub_fired == 1 && g_ub_call < recs.size() ? (int) g_ub_call : -1;
    bool call_ok = i_call >= 0 && recs[i_call].input && !recs[i_call].draft;
    llama_pos max_a = -1;
    llama_pos max_b = -1;
    std::vector<int> ub_seqs; // the sequence of each ubatch of the call, -1 for a ubatch of several
    if (call_ok) {
        for (const auto & r : recs[i_call].rows) {
            call_ok = call_ok && (r.seq == 0 || r.seq == 1) && r.pos >= (llama_pos) pa.size();
            if (r.seq == 0) {
                max_a = std::max(max_a, r.pos);
            }
            if (r.seq == 1) {
                max_b = std::max(max_b, r.pos);
            }
        }
        for (size_t j = i_call + 1; j < recs.size() && !recs[j].input; j++) {
            int seq = recs[j].rows.empty() ? -1 : recs[j].rows[0].seq;
            for (const auto & r : recs[j].rows) {
                seq = r.seq == seq ? seq : -1;
            }
            ub_seqs.push_back(seq);
        }
    }
    printf("fail-ub: the failed call: %zu rows, ubatches of seq", i_call >= 0 ? recs[i_call].rows.size() : 0);
    for (int s : ub_seqs) {
        printf(" %d", s);
    }
    printf(", last row of A in it %d, of B %d; %d polls of the graph of A's ubatch in it\n", max_a, max_b, g_ub_polls_a);
    check(call_ok && ub_seqs == std::vector<int>({ 0, 1 }),
            "fail-ub: the failed call held generated rows of A and B only (not C), in two ubatches, A's first");
    // the abort hit the ubatch of B: the memory held the rows of B of the call; the ubatch of A ran before (its graph was polled in the
    // call) and returned (the ubatch of B is placed after it). The polls are counted from the start of the call only if it was armed then
    check(call_ok && max_b >= g_ub_pos && g_ub_pos_b >= max_b, "fail-ub: the abort hit the ubatch of B of the failed call (B's rows of it in the memory)");
    if (call_ok && (size_t) i_call < g_ub_rec_arm) {
        invalid("fail-ub: armed after the failed call began: the polls of the ubatch of A are not all seen");
    } else {
        check(call_ok && g_ub_polls_a > 0 && max_a >= 0 && g_ub_pos_a >= max_a,
                "fail-ub: the ubatch of A of the failed call ran and returned before the ubatch of B was placed and aborted");
    }
    // C prompted in calls of its own: its prompt rows decoded before and after the failed call, its last position at the abort
    int n_c_before = 0;
    int n_c_after  = 0;
    for (size_t j = 0; i_call >= 0 && j < recs.size(); j++) {
        for (const auto & r : recs[j].rows) {
            if (recs[j].input && !recs[j].draft && r.seq == 2 && r.pos < (llama_pos) pc.size()) {
                (j < (size_t) i_call ? n_c_before : n_c_after)++;
            }
        }
    }
    printf("fail-ub: C (prompt of %zu): %d prompt rows decoded before the failed call, %d after; C at pos %d at the abort\n", pc.size(),
            n_c_before, n_c_after, g_ub_pos_c);
    check(n_c_after > 0, "fail-ub: C prompted after the failed call");

    check(!ra.ok && ra.err == "Decode aborted." && !rb.ok && rb.err == "Decode aborted.",
            "fail-ub: A and B, the owners of the call, end with \"Decode aborted.\"" + (ra.ok || rb.ok ? std::string(" (one completed)") : ""));
    auto is_prefix = [](const llama_tokens & got, const llama_tokens & all) {
        return !got.empty() && got.size() < all.size() && std::equal(got.begin(), got.end(), all.begin());
    };
    check(is_prefix(got_a, tok_a) && is_prefix(got_b, tok_b),
            string_format("fail-ub: A and B got the first %zu / %zu tokens of their requests alone, none twice", got_a.size(), got_b.size()));
    check(rc.ok && rc.tokens == tok_c, "fail-ub: C, not in the failed call, completes with the tokens of C alone");

    // the next request of A on its slot: no row of the failed call is reused, the tokens are those of A alone
    auto rd = srv.post(0, pa, data_n(n_gen, false, true));
    const auto r = test_server::wait(*rd);
    check(r.ok && r.n_cache == 0 && r.tokens == tok_a,
            string_format("fail-ub: the next request of A reuses no row of the failed call (%d cached) and gives the tokens of A alone", r.n_cache));

    srv.stop();
    g_ub_ctx = nullptr;
}

// the first difference of the token ids and the probabilities (as float bits) of every generated token and its 4 candidates (n_probs
// 4 on both sides); "" when they are the same (no tokens on either side is a difference)
static std::string probs_diff(const std::vector<completion_token_output> & a, const std::vector<completion_token_output> & b) {
    if (a.empty() || a.size() != b.size()) {
        return string_format("%zu vs %zu tokens", a.size(), b.size());
    }
    for (size_t i = 0; i < a.size(); i++) {
        if (a[i].tok != b[i].tok || memcmp(&a[i].prob, &b[i].prob, sizeof(float)) != 0) {
            return string_format("token %zu: %d p %.9g vs %d p %.9g", i, a[i].tok, a[i].prob, b[i].tok, b[i].prob);
        }
        if (a[i].probs.size() != 4 || b[i].probs.size() != 4) {
            return string_format("token %zu: %zu vs %zu candidates (4 wanted)", i, a[i].probs.size(), b[i].probs.size());
        }
        for (size_t k = 0; k < a[i].probs.size(); k++) {
            if (a[i].probs[k].tok != b[i].probs[k].tok || memcmp(&a[i].probs[k].prob, &b[i].probs[k].prob, sizeof(float)) != 0) {
                return string_format("token %zu candidate %zu: %d p %.9g vs %d p %.9g", i, k, a[i].probs[k].tok, a[i].probs[k].prob,
                        b[i].probs[k].tok, b[i].probs[k].prob);
            }
        }
    }
    return "";
}

// the same token ids, and every probability within tol of the other side (a check with a declared tolerance, not equality)
static bool probs_close(const std::vector<completion_token_output> & a, const std::vector<completion_token_output> & b, float tol) {
    if (a.empty() || a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); i++) {
        if (a[i].tok != b[i].tok || !(std::fabs(a[i].prob - b[i].prob) <= tol) || a[i].probs.size() != 4 || b[i].probs.size() != 4) {
            return false;
        }
        for (size_t k = 0; k < 4; k++) {
            if (a[i].probs[k].tok != b[i].probs[k].tok || !(std::fabs(a[i].probs[k].prob - b[i].probs[k].prob) <= tol)) {
                return false;
            }
        }
    }
    return true;
}

// fail-draft / fail-draft-split: a draft decode call of the owners fails inside the call (the test hook of common), C does not take part
static void run_fail_draft(const common_params & params_in, bool unified) {
    const char * name = unified ? "fail-draft" : "fail-draft-split";
    common_params params = base_params(params_in);
    params.kv_unified = unified;
    params.n_parallel = unified ? 3 : 2;
    params.n_ctx      = 512;
    const bool sched_inv = params.sched_invariant;

    const char * flag = getenv("LLAMA_TEST_FLAG");
    if (flag == nullptr || strcmp(flag, "1") != 0) {
        check(false, string_format("%s: LLAMA_TEST_FLAG=1 (the draft failure hook needs it)", name));
        return;
    }

    // C keeps the batch's slot in the unified case (slot 0); in the split case the failing owner has it. C drafts in the same calls as
    // the owners until its last token, which has no draft: the first draft call of the owners alone (the hook's call) is in that step
    const int sc = unified ? 0 : 1;
    const std::vector<int> owners = unified ? std::vector<int>({ 1, 2 }) : std::vector<int>({ 0 });
    const std::string hook = unified ? "1:1,2" : "1:0";
    const int n_prompt = 8;
    auto n_gen = [&](int s) { return s == sc ? 6 : 16; };
    // C also returns the probabilities of its top 4 candidates at every token: its logits, compared bit for bit with C alone (one KV
    // stream per slot)
    auto data_n = [&](int s, bool stream) {
        json d = { { "n_predict", n_gen(s) }, { "temperature", 0.0 }, { "cache_prompt", false }, { "ignore_eos", true }, { "return_tokens", true },
                   { "stream", stream } };
        if (s == sc) {
            d["n_probs"] = 4;
        }
        return d;
    };

    // each request alone, in a server of its own
    std::vector<test_server::result> alone(params.n_parallel);
    int n_vocab = 0;
    for (int s = 0; s < params.n_parallel; s++) {
        test_server srv;
        if (!srv.start(params)) {
            check(false, string_format("%s: the server context loads the model", name));
            return;
        }
        n_vocab = llama_vocab_n_tokens(srv.vocab);
        auto rd = srv.post(s, make_tokens(n_prompt, 31 + s, n_vocab), data_n(s, false));
        alone[s] = test_server::wait(*rd);
        check(alone[s].ok && (int) alone[s].tokens.size() == n_gen(s) && (s != sc || (int) alone[s].probs.size() == n_gen(s)),
                string_format("%s: slot %d alone", name, s));
        srv.stop();
    }

    // the requests of an attempt without the hook: no error, C's tokens and top-4 probabilities equal C alone as bits
    std::vector<int64_t> n_draft_nohook(params.n_parallel, -1);
    {
        test_server srv;
        if (!srv.start(params)) {
            check(false, string_format("%s: the server context loads the model (no hook)", name));
            return;
        }
        std::vector<std::unique_ptr<server_response_reader>> rds(params.n_parallel);
        rds[sc] = srv.post(sc, make_tokens(n_prompt, 31 + sc, n_vocab), data_n(sc, false));
        for (int s : owners) {
            rds[s] = srv.post(s, make_tokens(n_prompt, 31 + s, n_vocab), data_n(s, false));
        }
        bool ok = true;
        test_server::result rc;
        for (int s = 0; s < params.n_parallel; s++) {
            const auto r = test_server::wait(*rds[s]);
            ok = ok && r.ok && (int) r.tokens.size() == n_gen(s);
            n_draft_nohook[s] = r.n_draft;
            if (s == sc) {
                rc = r;
            }
        }
        const std::string pdiff = probs_diff(rc.probs, alone[sc].probs);
        check(ok && rc.tokens == alone[sc].tokens && pdiff.empty(),
                string_format("%s: the same requests without the hook end without an error, C's tokens and top-4 probabilities (bits) equal C alone%s",
                    name, pdiff.empty() ? "" : (": " + pdiff).c_str()));
        srv.stop();
    }

    // the must-PASS control: early ends of the draft rounds (p-min), no hook; the same requests, sent as in the run without the hook
    {
        common_params pc = params;
        pc.speculative.draft.p_min = 0.95f;
        test_server srv;
        if (!srv.start(pc)) {
            check(false, string_format("%s: the server context loads the model (control)", name));
            return;
        }
        std::vector<std::unique_ptr<server_response_reader>> rds(params.n_parallel);
        rds[sc] = srv.post(sc, make_tokens(n_prompt, 31 + sc, n_vocab), data_n(sc, false));
        for (int s : owners) {
            rds[s] = srv.post(s, make_tokens(n_prompt, 31 + s, n_vocab), data_n(s, false));
        }
        bool ok = true;
        int64_t n_draft = 0, n_draft_p0 = 0;
        for (int s = 0; s < params.n_parallel; s++) {
            const auto r = test_server::wait(*rds[s]);
            ok = ok && r.ok && (int) r.tokens.size() == n_gen(s) && r.n_draft >= 0 && n_draft_nohook[s] >= 0;
            n_draft    += r.n_draft;
            n_draft_p0 += n_draft_nohook[s];
        }
        // (the tokens are not compared: other draft lengths give other verify batches)
        check(ok, string_format("%s: control (p-min 0.95, draft rounds that end early, no hook): every request ends without an error", name));
        // the early ends happened: fewer drafted tokens than the same requests sent the same way with p-min 0 (the run without the hook)
        check(ok && n_draft < n_draft_p0,
                string_format("%s: control: the draft rounds ended early (%lld drafted tokens, %lld with p-min 0)", name, (long long) n_draft, (long long) n_draft_p0));
        srv.stop();
    }

    bool judged = false;
    for (int attempt = 1; attempt <= 4 && !judged; attempt++) {
        set_env("LLAMA_TEST_DRAFT_FAIL", hook.c_str());
        test_server srv;
        const bool started = srv.start(params);
        set_env("LLAMA_TEST_DRAFT_FAIL", nullptr);
        if (!started) {
            check(false, string_format("%s: the server context loads the model", name));
            return;
        }
        take_records();
        // C first, so that it does not start after the owners; the owners stream (the tokens before their error), C does not (its final
        // result holds all its tokens)
        std::vector<std::unique_ptr<server_response_reader>> rds(params.n_parallel);
        rds[sc] = srv.post(sc, make_tokens(n_prompt, 31 + sc, n_vocab), data_n(sc, false));
        for (int s : owners) {
            rds[s] = srv.post(s, make_tokens(n_prompt, 31 + s, n_vocab), data_n(s, true));
        }
        std::vector<test_server::result> r(params.n_parallel);
        for (int s = 0; s < params.n_parallel; s++) {
            r[s] = test_server::wait(*rds[s]);
        }
        const auto recs = take_records();

        // the last draft call with a row of the first owner (the step before the failed one), and the first target call after it
        int i_dft = -1;
        for (int i = 0; i < (int) recs.size(); i++) {
            for (const auto & row : recs[i].rows) {
                if (recs[i].input && recs[i].draft && row.seq == owners[0]) {
                    i_dft = i;
                }
            }
        }
        int i_tgt = -1;
        for (int i = i_dft + 1; i_dft >= 0 && i < (int) recs.size() && i_tgt < 0; i++) {
            if (recs[i].input && !recs[i].draft) {
                i_tgt = i;
            }
        }
        std::vector<int> seqs_dft;
        for (int i = 0; i_dft >= 0 && i < (int) recs[i_dft].rows.size(); i++) {
            if (std::find(seqs_dft.begin(), seqs_dft.end(), recs[i_dft].rows[i].seq) == seqs_dft.end()) {
                seqs_dft.push_back(recs[i_dft].rows[i].seq);
            }
        }
        std::sort(seqs_dft.begin(), seqs_dft.end());
        // the target call of that step holds C's rows only: its generated row, and its draft when C drafted (one step before its last
        // token C may draft step 0 only, its limit, then the hook's step-1 call of the owners is in that step and C is not in it)
        bool c_in_step = i_tgt >= 0 && !recs[i_tgt].rows.empty();
        for (int i = 0; c_in_step && i < (int) recs[i_tgt].rows.size(); i++) {
            c_in_step = recs[i_tgt].rows[i].seq == sc && recs[i_tgt].rows[i].pos >= n_prompt;
        }
        std::vector<int> owners_c = owners;
        owners_c.push_back(sc);
        std::sort(owners_c.begin(), owners_c.end());
        printf("%s: attempt %d:", name, attempt);
        for (int s = 0; s < params.n_parallel; s++) {
            printf(" slot %d %s (%zu tokens)", s, r[s].ok ? "ok" : r[s].err.c_str(), r[s].tokens.size());
        }
        printf("; the last draft call of slot %d: seqs", owners[0]);
        for (int q : seqs_dft) {
            printf(" %d", q);
        }
        printf("; the next target call: %zu rows%s\n", i_tgt >= 0 ? recs[i_tgt].rows.size() : 0, c_in_step ? " (C's rows)" : "");

        if (!sched_inv) {
            bool ok = true;
            for (int s = 0; s < params.n_parallel; s++) {
                ok = ok && r[s].ok;
            }
            check(ok, string_format("%s (switch off): the failed proposal is dropped, every request ends without an error", name));
            judged = true;
            break;
        }
        // the owners of the failed call each end with the error, and C (never in a failed call) is C alone, in every attempt
        bool owners_failed = true;
        bool owners_prefix = true;
        for (int s : owners) {
            owners_failed = owners_failed && !r[s].ok && r[s].err == "failed to draft";
            owners_prefix = owners_prefix && !r[s].tokens.empty() && r[s].tokens.size() < alone[s].tokens.size() &&
                std::equal(r[s].tokens.begin(), r[s].tokens.end(), alone[s].tokens.begin());
        }
        check(owners_failed, string_format("%s: the owners of the failed draft call each end with \"failed to draft\"", name));
        check(owners_prefix, string_format("%s: the owners got the first tokens of their requests alone before the error, none twice", name));
        // the probabilities as bits only with one KV stream per slot: in one KV cache C's cells lie next to the other slots' cells,
        // which the attention of this model reads (the known placement channel of the unified cache), so there they are observed only
        const std::string pdiff = probs_diff(r[sc].probs, alone[sc].probs);
        if (unified) {
            // NOT bit-equal here (bit equality is a separate gate); tolerance 1e-6 on a probability: about 300 x the difference seen
            // at C's last token (4e-9), far below what turns a greedy token
            check(r[sc].ok && r[sc].tokens == alone[sc].tokens && probs_close(r[sc].probs, alone[sc].probs, 1e-6f),
                    string_format("%s: C, not in the failed draft call, completes with the tokens of C alone and its top-4 probabilities within 1e-6 (not bits)", name));
            printf("%s: attempt %d: C's top-4 probabilities vs C alone as bits (unified cache): %s\n", name, attempt, pdiff.empty() ? "same bits" : pdiff.c_str());
        } else {
            check(r[sc].ok && r[sc].tokens == alone[sc].tokens && pdiff.empty(),
                    string_format("%s: C, not in the failed draft call, completes with the tokens and the top-4 probabilities (bits) of C alone%s", name,
                        pdiff.empty() ? "" : (": " + pdiff).c_str()));
        }
        if (!((seqs_dft == owners || seqs_dft == owners_c) && c_in_step)) {
            printf("%s: attempt %d not judged for C: C was not in the server step of the failed draft call (timing), again\n", name, attempt);
            srv.stop();
            continue;
        }
        judged = true;
        auto rd = srv.post(owners[0], make_tokens(n_prompt, 31 + owners[0], n_vocab), data_n(owners[0], false));
        const auto ra = test_server::wait(*rd);
        check(ra.ok && ra.tokens == alone[owners[0]].tokens,
                string_format("%s: the server goes on: the next request of slot %d gives its tokens alone", name, owners[0]));
        srv.stop();
    }
    check(judged, string_format("%s: an attempt with C in the server step of the failed draft call (the control is shown)", name));
}

// draft-full: a draft decode call of A and B that finds no memory slot (the test hook LLAMA_TEST_DRAFT_FULL=1:1,2 returns 1 once without
// decoding) next to an idle slot K with a state (no prompt cache: an idle state stays in its slot when other tasks start), and with no idle
// slot; and the same requests without the hook (room)
static void run_draft_full(const common_params & params_in) {
    common_params params = base_params(params_in);
    params.n_parallel = 3;
    params.n_ctx      = 512;

    const char * flag = getenv("LLAMA_TEST_FLAG");
    if (flag == nullptr || strcmp(flag, "1") != 0) {
        check(false, "draft-full: LLAMA_TEST_FLAG=1 (the hook needs it)");
        return;
    }

    struct run_t {
        bool loaded = false;
        test_server::result k, a, b, k_next;
        std::vector<std::string> log;
        bool log_ok   = false; // the log of the arm was read up to its marker
        int  n_kept_k = 0;
    };
    // K (slot 0) completes and keeps its state, then A (slot 1, temperature 0) and B (slot 2, temperature 0.6, seed 7) generate; then
    // the next request of K on slot 0
    auto run = [&](const char * hook, bool with_k) {
        run_t res;
        if (hook) {
            set_env("LLAMA_TEST_DRAFT_FULL", hook);
        }
        test_server srv;
        res.loaded = srv.start(params);
        set_env("LLAMA_TEST_DRAFT_FULL", nullptr);
        if (!res.loaded) {
            return res;
        }
        const int n_vocab = llama_vocab_n_tokens(srv.vocab);
        const llama_tokens pk = make_tokens(40, 51, n_vocab);
        take_records();
        res.log_ok = take_common_log(res.log);
        if (with_k) {
            auto rd = srv.post(0, pk, { { "n_predict", 4 }, { "temperature", 0.0 }, { "cache_prompt", true }, { "ignore_eos", true }, { "return_tokens", true } });
            res.k = test_server::wait(*rd);
        }
        const json da = { { "n_predict", 12 }, { "temperature", 0.0 }, { "cache_prompt", true }, { "ignore_eos", true }, { "return_tokens", true },
                          { "n_probs", 4 } };
        json db = da;
        db["temperature"] = 0.6;
        db["seed"]        = 7;
        auto rda = srv.post(1, make_tokens(30, 52, n_vocab), da);
        auto rdb = srv.post(2, make_tokens(30, 53, n_vocab), db);
        res.a   = test_server::wait(*rda);
        res.b   = test_server::wait(*rdb);
        res.log_ok = take_common_log(res.log) && res.log_ok;
        take_records();
        if (with_k && res.k.ok) {
            llama_tokens next = pk;
            next.insert(next.end(), res.k.tokens.begin(), res.k.tokens.end());
            const llama_tokens add = make_tokens(4, 54, n_vocab);
            next.insert(next.end(), add.begin(), add.end());
            res.n_kept_k = (int) (pk.size() + res.k.tokens.size()) - 1;
            auto rd = srv.post(0, next, { { "n_predict", 1 }, { "temperature", 0.0 }, { "cache_prompt", true } });
            res.k_next = test_server::wait(*rd);
        }
        srv.stop();
        return res;
    };
    auto counts = [](const run_t & r) {
        if (!r.log_ok) {
            return std::string("the log was not read up to its marker");
        }
        return string_format("hook %d, cleared %d, purged %d, decoded again %d, no idle slot %d", count_lines(r.log, k_clog_hook),
                count_lines(r.log, k_clog_cleared), count_lines(r.log, k_clog_purged), count_lines(r.log, k_clog_again), count_lines(r.log, k_clog_none));
    };
    auto show = [&](const char * what, const run_t & r) {
        printf("draft-full: %s: K %s (%zu tokens, next request %d cached), A %s (%zu tokens, %" PRId64 " drafted, %zu draws), B %s (%zu tokens, %" PRId64
                " drafted, %zu draws); %s\n", what, r.k.ok ? "ok" : r.k.err.c_str(), r.k.tokens.size(), r.k_next.n_cache, r.a.ok ? "ok" : r.a.err.c_str(),
                r.a.tokens.size(), r.a.n_draft, draws_of(r.log, 1).size(), r.b.ok ? "ok" : r.b.err.c_str(), r.b.tokens.size(), r.b.n_draft,
                draws_of(r.log, 2).size(), counts(r).c_str());
    };

    // room: no hook
    const run_t room = run(nullptr, true);
    if (!room.loaded) {
        check(false, "draft-full: the server context loads the model");
        return;
    }
    show("room", room);
    check(room.k.ok && room.a.ok && room.b.ok && room.k_next.ok && room.k_next.n_cache >= room.n_kept_k,
            "draft-full: room: K, A and B complete, K's next request reuses its state");
    if (!room.log_ok) {
        invalid("draft-full: room: the common log was not read up to its marker: the comparisons with the run with room are not judged");
    } else {
        check(!draws_of(room.log, 1).empty() && !draws_of(room.log, 2).empty() && counts(room) == "hook 0, cleared 0, purged 0, decoded again 0, no idle slot 0",
                "draft-full: room: A and B draft, no call finds no room");
    }

    // each attempt is JUDGED (the hook fired once: the arm's checks follow), INELIGIBLE (its log shows no hook: A and B never drafted in
    // one call at step 1) or INVALID (its log was not read up to its marker); the checks that do not need the hook are judged in every
    // attempt; none of 4 JUDGED = INVALID (not exercised)
    auto attempts = [&](const char * what, bool with_k, run_t & r) {
        int n_inel = 0, n_inv = 0;
        for (int attempt = 1; attempt <= 4; attempt++) {
            r = run("1:1,2", with_k);
            if (!r.loaded) {
                check(false, "draft-full: the server context loads the model");
                return false;
            }
            show(string_format("%s, attempt %d", what, attempt).c_str(), r);
            const int n_hook = r.log_ok ? count_lines(r.log, k_clog_hook) : -1;
            const char * rec = !r.log_ok ? "INVALID (its log was not read up to its marker)" : n_hook == 1 ? "JUDGED" :
                               n_hook == 0 ? "INELIGIBLE (the hook did not fire)" : "INVALID (the hook fired more than once)";
            printf("draft-full: %s, attempt %d: %s\n", what, attempt, rec);
            // without the hook too: K completes; A and B end without an error other than "failed to draft" (the idle slot: none)
            auto ends = [&](const test_server::result & x) { return x.ok || (!with_k && x.err == "failed to draft"); };
            check((!with_k || r.k.ok) && ends(r.a) && ends(r.b),
                    string_format("draft-full: %s: in every attempt K completes, A and B end without an unexpected error", what));
            if (n_hook == 1) {
                return true;
            }
            n_inel += r.log_ok && n_hook == 0;
            n_inv  += !(r.log_ok && n_hook == 0);
        }
        invalid(string_format("draft-full: %s: no attempt of 4 with the hook fired once (%d ineligible, %d invalid): not exercised", what, n_inel, n_inv));
        return false;
    };

    // an idle slot: it is cleared, the same rows are decoded again; A and B as with room
    run_t idle;
    if (attempts("idle slot", true, idle)) {
        check(counts(idle) == "hook 1, cleared 0, purged 1, decoded again 1, no idle slot 0" && count_lines(idle.log, "purging slot 0 with") == 1,
                "draft-full: idle slot: the call without room clears the idle slot K (slot 0, no prompt cache: purged) and decodes the same rows again");
        check(idle.a.ok && idle.b.ok && idle.k.ok, "draft-full: idle slot: K, A and B complete");
        check(!room.a.tokens.empty() && idle.a.tokens == room.a.tokens && idle.b.tokens == room.b.tokens && idle.a.n_draft == room.a.n_draft &&
                idle.b.n_draft == room.b.n_draft && idle.a.n_draft > 0 && idle.b.n_draft > 0,
                "draft-full: idle slot: A (temperature 0) and B (temperature 0.6, seed 7) give the tokens and the drafted token counts of the run with room");
        check(probs_close(idle.a.probs, room.a.probs, 1e-6f) && probs_close(idle.b.probs, room.b.probs, 1e-6f),
                "draft-full: idle slot: the top-4 probabilities of A and B within 1e-6 of the run with room (not bits: the cleared cells of K change the "
                "placement in the one KV cache)");
        const auto da_i = draws_of(idle.log, 1), da_r = draws_of(room.log, 1), db_i = draws_of(idle.log, 2), db_r = draws_of(room.log, 2);
        if (room.log_ok) {
            check(!da_r.empty() && !db_r.empty() && da_i == da_r && db_i == db_r,
                    string_format("draft-full: idle slot: the draft samples of A and B (candidate, position, token, probability to 3 decimals) are the %zu / %zu "
                        "lines of the run with room: no sample added, none changed", da_r.size(), db_r.size()));
        }
        // the witness lines of the drafter (LLAMA_TEST_FLAG=1)
        const auto rr = retry_rows(idle.log);
        check(rr.size() == 1 && rr[0].first.size() == 16 && rr[0].first == rr[0].second,
                "draft-full: idle slot: the rows decoded again are the rows of the first attempt (hash of the tokens, positions, sequences, flags and "
                "state bytes)");
        bool  same_draws = true;
        int   n_calls = 0, n_cand_eq = 0, n_top = 0;
        float d_top = 0.0f;
        for (int seq : { 1, 2 }) {
            const auto wi = draw_wits(idle.log, seq);
            const auto wr = draw_wits(room.log, seq);
            same_draws = same_draws && !wr.empty() && wi.size() == wr.size();
            for (size_t c = 0; same_draws && c < wr.size(); c++) {
                same_draws = wi[c].draws == wr[c].draws && wi[c].top.size() == wr[c].top.size();
                for (size_t k = 0; same_draws && k < wr[c].top.size(); k++) {
                    d_top = std::max(d_top, std::fabs(wi[c].top[k] - wr[c].top[k]));
                    n_top++;
                }
                n_calls++;
                n_cand_eq += wi[c].cand == wr[c].cand;
            }
        }
        // the probabilities of the drafter are not expected equal after the eviction: the later cells of A and B land elsewhere in the one
        // KV cache (observed, not checked)
        printf("draft-full: idle slot: %d draft calls of A and B, %d with the same candidate bits as the run with room; %d samples, largest "
                "difference of the top probability %.3g (observed, not checked)\n", n_calls, n_cand_eq, n_top, d_top);
        if (room.log_ok) {
            check(same_draws, "draft-full: idle slot: per draft call of A and B the count of samples and the proposal equal the run with room (no sample added)");
        }
        check(idle.k_next.ok && idle.k_next.n_cache == 0,
                string_format("draft-full: idle slot: K's state was cleared, its next request reuses no token (got %d)", idle.k_next.n_cache));
    }

    // no idle slot (K not sent): the call fails, A and B each end with one error
    run_t none;
    if (attempts("no idle slot", false, none)) {
        check(counts(none) == "hook 1, cleared 0, purged 0, decoded again 0, no idle slot 1",
                "draft-full: no idle slot: the call without room finds no idle slot to clear, nothing is decoded again");
        check(!none.a.ok && none.a.err == "failed to draft" && !none.b.ok && none.b.err == "failed to draft",
                "draft-full: no idle slot: A and B, the owners of the call, each end with \"failed to draft\"");
    }
}

// draft-decline: the pause of a draft call without room is declined, or the errors of a failed draft call cannot all be sent
static void run_draft_decline(const common_params & params_in) {
    common_params params = base_params(params_in);
    params.n_parallel = 3;
    params.n_ctx      = 512;

    const char * flag = getenv("LLAMA_TEST_FLAG");
    if (flag == nullptr || strcmp(flag, "1") != 0) {
        check(false, "draft-decline: LLAMA_TEST_FLAG=1 (the hooks need it)");
        return;
    }

    struct arm_t {
        const char * name;
        const char * full;    // LLAMA_TEST_DRAFT_FULL
        const char * fail;    // LLAMA_TEST_DRAFT_FAIL
        const char * decline; // LLAMA_TEST_PAUSE_DECLINE
        const char * dfs;     // LLAMA_TEST_DFS_THROW
        bool noreader;        // the waiting id of A is removed from the result queue after it is posted
    };
    const arm_t arms[] = {
        { "terminate",      "1:1,2", nullptr,  "terminate", nullptr, false },
        { "throw",          "1:1,2", nullptr,  "throw",     nullptr, false },
        { "fatal",          nullptr, "1:1,2",  nullptr,     "1",     false },
        { "fatal2",         "1:1,2", nullptr,  "throw",     "1",     false },
        { "fatal-send",     nullptr, "1:1,2",  nullptr,     "send",  false },
        { "fatal-noreader", nullptr, "1:1,2",  nullptr,     "1",     true  },
    };
    const std::vector<std::string> hooks = { "LLAMA_TEST_DRAFT_FULL", "LLAMA_TEST_DRAFT_FAIL", "LLAMA_TEST_PAUSE_DECLINE", "LLAMA_TEST_DFS_THROW" };
    const std::string fdraft = "failed to draft";
    const std::string werr   = "test hook: a task of the worker throws";

    for (const auto & arm : arms) {
        const bool fatal   = arm.dfs != nullptr;
        const bool in_send = fatal && strcmp(arm.dfs, "send") == 0;
        int n_inel = 0, n_inv = 0;
        bool judged = false;
        for (int attempt = 1; attempt <= 4 && !judged; attempt++) {
            const char * vals[] = { arm.full, arm.fail, arm.decline, arm.dfs };
            for (size_t h = 0; h < hooks.size(); h++) {
                if (vals[h]) {
                    set_env(hooks[h].c_str(), vals[h]);
                }
            }
            test_server srv;
            const bool loaded = srv.start(params);
            for (const auto & h : hooks) {
                set_env(h.c_str(), nullptr);
            }
            if (!loaded) {
                check(false, "draft-decline: the server context loads the model");
                return;
            }
            const int n_vocab = llama_vocab_n_tokens(srv.vocab);

            // K completes and keeps its state on slot 0 (an idle slot for the call without room)
            const llama_tokens pk = make_tokens(40, 61, n_vocab);
            auto rdk = srv.post(0, pk, { { "n_predict", 4 }, { "temperature", 0.0 }, { "cache_prompt", true }, { "ignore_eos", true } });
            const auto rk = test_server::wait(*rdk, {}, 300);
            std::vector<std::string> lines;
            bool log_ok = take_common_log(lines);

            const json da = { { "n_predict", 12 }, { "temperature", 0.0 }, { "cache_prompt", true }, { "ignore_eos", true } };
            int id_a = -1, id_b = -1;
            auto rda = srv.post(1, make_tokens(30, 62, n_vocab), da, {}, &id_a);
            auto rdb = srv.post(2, make_tokens(30, 63, n_vocab), da, {}, &id_b);
            if (arm.noreader) {
                rda->queue_results.remove_waiting_task_id(id_a);
            }
            // fatal-send, fatal-noreader: A gets no end, its read ends when the loop ended (at most 60 s)
            const auto ra = in_send || arm.noreader ? srv.wait_loop(*rda, 60) : test_server::wait(*rda, {}, 300);
            test_server::result rb;
            test_server::result rn; // the next request (throw)
            if (!fatal) {
                rb = test_server::wait(*rdb, {}, 300);
                if (strcmp(arm.name, "throw") == 0) {
                    auto rd = srv.post(0, make_tokens(20, 64, n_vocab), { { "n_predict", 2 }, { "temperature", 0.0 }, { "cache_prompt", false } });
                    rn = test_server::wait(*rd, {}, 300);
                }
            }
            srv.stop();
            if (fatal) {
                // what the server sent before its loop ended
                rb = test_server::wait(*rdb, {}, 0);
            }
            log_ok = take_common_log(lines) && log_ok;

            const int n_hook = count_lines(lines, arm.full ? "LLAMA_TEST_DRAFT_FULL: the draft decode call at step" :
                                                             "LLAMA_TEST_DRAFT_FAIL: the draft decode call at step");
            auto n_err = [&](int id, const std::string & what) {
                return count_lines(lines, string_format("task id = %d, error: %s", id, what.c_str()));
            };
            const int ea = n_err(id_a, ""), eb = n_err(id_b, "");
            const char * rec = !log_ok ? "INVALID (the log was not read up to its marker)" : n_hook == 1 ? "JUDGED" :
                               n_hook == 0 ? "INELIGIBLE (the hook did not fire)" : "INVALID (the hook fired more than once)";
            printf("draft-decline: %s, attempt %d: %s; K %s, A %s, B %s%s; error lines A %d, B %d; loop %s\n", arm.name, attempt, rec,
                    rk.ok ? "ok" : rk.err.c_str(), ra.ok ? "ok" : ra.err.c_str(), rb.ok ? "ok" : rb.err.c_str(),
                    strcmp(arm.name, "throw") == 0 ? (rn.ok ? ", next request ok" : (", next request " + rn.err).c_str()) : "", ea, eb,
                    srv.loop_threw ? ("ended with: " + srv.loop_err).c_str() : "ended without an exception");

            // in every attempt: K completes, A ends either complete or with "failed to draft"
            check(rk.ok && (ra.ok || ra.err == (in_send || arm.noreader ? "no result" : fdraft)),
                    string_format("draft-decline: %s: in every attempt K completes, A ends without an unexpected error", arm.name));
            if (!log_ok || n_hook != 1) {
                n_inel += log_ok && n_hook == 0;
                n_inv  += !(log_ok && n_hook == 0);
                continue;
            }
            judged = true;

            const int n_cant  = count_lines(lines, "the queue cannot pause");
            const int n_clear = count_lines(lines, k_clog_cleared) + count_lines(lines, k_clog_purged) + count_lines(lines, k_clog_again);
            const int n_pre   = count_lines(lines, "pre_decode() failed: " + werr);
            const std::string name = string_format("draft-decline: %s: ", arm.name);
            if (!fatal) {
                check(!ra.ok && ra.err == fdraft && !rb.ok && rb.err == fdraft, name + "A and B each end with \"failed to draft\"");
                check(ea == 1 && n_err(id_a, fdraft) == 1 && eb == 1 && n_err(id_b, fdraft) == 1,
                        name + "one error line each for A and B (\"failed to draft\"), no second one");
                check(n_cant == 1 && n_clear == 0, name + "one \"the queue cannot pause\" line, nothing cleared or decoded again");
                check(!srv.loop_threw, name + "the loop ends without an exception");
            }
            if (strcmp(arm.name, "throw") == 0) {
                check(n_pre == 1, name + "the exception of the worker goes on after the errors (one \"pre_decode() failed\" line)");
                check(rn.ok, name + "the server answers the next request");
            }
            if (fatal) {
                const bool first2 = arm.decline != nullptr;
                const std::string want = "the errors of a failed draft call were not all sent: LLAMA_TEST_DFS_THROW";
                if (in_send) {
                    check(!ra.ok && ra.err == "no result" && ea == 0, name + "A, the first owner, whose send threw before the enqueue, gets no error and no result");
                } else if (arm.noreader) {
                    check(!ra.ok && ra.err == "no result" && ea == 1 && n_err(id_a, fdraft) == 1,
                            name + "A, whose reader is gone, gets no result: its error was sent once (one error line), not enqueued");
                    check(count_lines(lines, "the error was not enqueued: no reader waits for this request") == 1, name + "one \"not enqueued\" line (A)");
                } else {
                    check(!ra.ok && ra.err == fdraft && ea == 1 && n_err(id_a, fdraft) == 1, name + "A, the first owner, ends with one error \"failed to draft\"");
                }
                if (arm.noreader) {
                    check(!rb.ok && rb.err == fdraft && eb == 1 && n_err(id_b, fdraft) == 1, name + "B, whose error was enqueued before the throw, ends with one error \"failed to draft\"");
                } else {
                    check(!rb.ok && rb.err == "no result" && eb == 0, name + "B, released after the throw, gets no error and no result");
                }
                check(count_lines(lines, in_send ? "errors enqueued for slots (none), no reader for slots (none), the send threw for slots 1, released without one: 2 - fatal" :
                                    arm.noreader ? "errors enqueued for slots 2, no reader for slots 1, the send threw for slots (none), released without one: (none) - fatal" :
                                                   "errors enqueued for slots 1, no reader for slots (none), the send threw for slots (none), released without one: 2 - fatal") == 1,
                        name + "the server names the slots with and without their error");
                check(srv.loop_threw && srv.loop_err.rfind(want, 0) == 0 &&
                        (first2 ? srv.loop_err.find("; first exception: " + werr) != std::string::npos : srv.loop_err.find("first exception") == std::string::npos),
                        name + (first2 ? "the loop ends with the fatal error, the exception of the worker kept as the first one"
                                       : "the loop ends with the fatal error of the throw"));
                check(n_pre == 0 && count_lines(lines, "pre_decode() failed") == 0, name + "update_slots() does not handle the fatal error");
            }
        }
        if (!judged) {
            invalid(string_format("draft-decline: %s: no attempt of 4 with its fault hook fired once (%d ineligible, %d invalid): not exercised", arm.name, n_inel, n_inv));
        }
    }
}

// unusable: one call of the arm's context fails while its memory refuses the removals of the cleanup. The abort callback runs on the
// thread of the server (between the nodes of a ubatch); the positions are those of seq 0 (A) in the two memories at that time
struct unusable_hook {
    std::atomic<int>          mode{0};          // 0 off, 1 target, 2 mirror, 3 draft
    std::atomic<int>          fired{0};
    llama_pos                 from    = -1;     // the target's last position of A at the first callback after the arming
    llama_pos                 pos_tgt = -1;     // at the fire
    llama_pos                 pos_dft = -1;
    llama_context *           ctx_tgt = nullptr;
    llama_context *           ctx_dft = nullptr;
    llama_memory_hybrid_idx * mem     = nullptr; // the memory that refuses (set at the fire)
};
static unusable_hook g_u;

static bool unusable_cb(void * data) {
    const int role = (int) (intptr_t) data; // 1 the target context, 2 the draft context
    const int mode = g_u.mode.load();
    if (mode == 0 || g_u.fired.load() > 0) {
        return false;
    }
    const llama_pos pt = llama_memory_seq_pos_max(llama_get_memory(g_u.ctx_tgt), 0);
    const llama_pos pd = llama_memory_seq_pos_max(llama_get_memory(g_u.ctx_dft), 0);
    if (g_u.from < 0) {
        g_u.from = pt;
        return false;
    }
    const bool fire = pt >= g_u.from + 2 && (role == 1 ? mode == 1 : (mode == 2 && pd == pt) || (mode == 3 && pd > pt));
    if (!fire) {
        return false;
    }
    auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(role == 1 ? g_u.ctx_tgt : g_u.ctx_dft));
    if (mem == nullptr) {
        return false; // no fire: the arm is INVALID
    }
    mem->test_refuse_seq_rm(1);
    g_u.mem     = mem;
    g_u.pos_tgt = pt;
    g_u.pos_dft = pd;
    g_u.fired++;
    return true;
}

static void run_unusable(const common_params & params_in) {
    common_params params = base_params(params_in);

    struct arm_t {
        const char * name;
        const char * which; // the context that becomes unusable
        const char * where; // the server path that must find it
    };
    const arm_t arms[] = {
        { "target", "target", "a decode call of the target" },
        { "mirror", "draft",  "the MTP mirror of a decode call" },
        { "draft",  "draft",  "a draft call" },
    };
    const char * only = getenv("LLAMA_TEST_SCHED_UNUSABLE");
    if (only != nullptr && strcmp(only, "target") != 0 && strcmp(only, "mirror") != 0 && strcmp(only, "draft") != 0) {
        check(false, string_format("unusable: LLAMA_TEST_SCHED_UNUSABLE=%s is not target, mirror or draft", only));
        return;
    }

    for (int m = 0; m < 3; m++) {
        const arm_t & arm = arms[m];
        if (only != nullptr && strcmp(only, arm.name) != 0) {
            continue;
        }
        const std::string name = string_format("unusable: %s: ", arm.name);
        g_u.mode = 0;
        g_u.fired = 0;
        g_u.from = g_u.pos_tgt = g_u.pos_dft = -1;
        g_u.mem = nullptr;

        test_server srv;
        if (!srv.start(params, [](server_context & ctx) {
                g_u.ctx_tgt = ctx.get_llama_context();
                g_u.ctx_dft = ctx.get_llama_context_dft();
                llama_set_abort_callback(g_u.ctx_tgt, unusable_cb, (void *) (intptr_t) 1);
                if (g_u.ctx_dft) {
                    llama_set_abort_callback(g_u.ctx_dft, unusable_cb, (void *) (intptr_t) 2);
                }
            })) {
            check(false, "unusable: the server context loads the model");
            return;
        }
        if (g_u.ctx_dft == nullptr) {
            invalid(name + "the server has no draft context");
            return;
        }
        const int n_vocab = llama_vocab_n_tokens(srv.vocab);
        std::vector<std::string> lines;
        bool log_ok = take_common_log(lines);

        const json data = { { "n_predict", 40 }, { "temperature", 0.0 }, { "cache_prompt", true }, { "ignore_eos", true }, { "stream", true } };
        int id_a = -1, id_b = -1;
        auto rda = srv.post(0, make_tokens(30, 81, n_vocab), data, {}, &id_a);
        auto rdb = srv.post(1, make_tokens(30, 82, n_vocab), data, {}, &id_b);
        test_server::result ra, rb;
        const bool started = test_server::first_token(*rda, ra, 2) && test_server::first_token(*rdb, rb, 2);
        g_u.mode = m + 1;

        // the end of each request: its error, or "no result" when the loop ended without one (at most 60 s)
        const auto t_end = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        auto finish = [&](server_response_reader & rd, test_server::result & r) {
            while (!r.ended) {
                test_server::add_next(rd, r, [&]() { return srv.loop_ended.load() || std::chrono::steady_clock::now() >= t_end; });
            }
        };
        finish(*rda, ra);
        finish(*rdb, rb);
        const auto t_loop = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!srv.loop_ended && std::chrono::steady_clock::now() < t_loop) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        const bool ended = srv.loop_ended.load();
        const int  fired = g_u.fired.load();
        const std::string err = std::string("the ") + arm.which + " context is unusable after a failed call, the server stops";
        const bool valid = started && fired == 1;
        printf("unusable: %s: hook fired %d; A %s, B %s; loop %s\n", arm.name, fired, ra.ok ? "ok" : ra.err.c_str(), rb.ok ? "ok" : rb.err.c_str(),
               !ended ? "running" : srv.loop_threw ? ("ended with: " + srv.loop_err).c_str() : "ended without an exception");
        fflush(stdout);

        // the claims on what the test saw itself come first (a server that goes on may fail later)
        if (valid) {
            check(!ra.ok && ra.err == err && !rb.ok && rb.err == err, name + "A and B each end with the error of the stop");
            check(ended && srv.loop_threw && srv.loop_err == err + " (" + arm.where + ")", name + "the loop ends with the stop");
        }

        // the next request, after the stop: no result (nothing serves on that context)
        auto rdn = srv.post(0, make_tokens(20, 83, n_vocab), { { "n_predict", 2 }, { "temperature", 0.0 }, { "cache_prompt", false } });
        const auto rn = srv.wait_loop(*rdn, 30);
        printf("unusable: %s: the next request: %s\n", arm.name, rn.ok ? "ok" : rn.err.c_str());
        fflush(stdout);
        if (valid) {
            check(!rn.ok && rn.err == "no result", name + "a next request gets no result");
        }

        // after the loop thread is joined: the memory counter, the contexts and the log
        srv.stop();
        const int  n_rm    = g_u.mem ? g_u.mem->test_seq_rm_calls() : 0;
        const bool use_tgt = llama_context_usable(g_u.ctx_tgt);
        const bool use_dft = llama_context_usable(g_u.ctx_dft);
        if (g_u.mem) {
            g_u.mem->test_refuse_seq_rm(0);
        }
        g_u.mode = 0;
        log_ok = take_common_log(lines) && log_ok;

        auto n_err = [&](int id, const std::string & what) {
            return count_lines(lines, string_format("task id = %d, error: %s", id, what.c_str()));
        };
        int n_stop_any = 0;
        std::string stop_line;
        for (const auto & l : lines) {
            const size_t k = l.find("unusable after a failed call, the server stops; errors enqueued for");
            if (k != std::string::npos) {
                n_stop_any++;
                stop_line = l;
            }
        }
        printf("unusable: %s: positions of A at the fire: target %d, draft %d (armed at %d); removals refused %d; target %s, draft %s; error lines A %d, B %d;"
               " stop lines %d%s%s\n", arm.name, g_u.pos_tgt, g_u.pos_dft, g_u.from, n_rm, use_tgt ? "usable" : "unusable", use_dft ? "usable" : "unusable",
               n_err(id_a, ""), n_err(id_b, ""), n_stop_any, n_stop_any ? ", the last: " : "", stop_line.c_str());

        if (!valid || !log_ok || n_rm < 1) {
            invalid(name + string_format("not exercised (both requests started: %s, the hook fired %d times, log read: %s, refused removals %d)",
                    started ? "yes" : "no", fired, log_ok ? "yes" : "no", n_rm));
        } else {
            const bool tgt = strcmp(arm.which, "target") == 0;
            check(tgt ? !use_tgt && use_dft : use_tgt && !use_dft, name + "the " + arm.which + " context is unusable after the failed call, the other one usable");
            check(n_err(id_a, "") == 1 && n_err(id_b, "") == 1, name + "one error line each for A and B");
            check(count_lines(lines, std::string(arm.where) + ": " + err + "; errors enqueued for slots 0 1, no reader for slots (none), without an error: (none)") == 1 &&
                  n_stop_any == 1, name + "one stop line, from " + arm.where + ", naming the slots with their error");
            check(count_lines(lines, "error: Compute error.") + count_lines(lines, "error: failed to draft") +
                  count_lines(lines, "error: failed to process speculative batch") == 0, name + "no error of another path (compute, draft, mirror)");
        }
    }
}

// unusable-exc, unusable-exc-mirror, nonstd-exc: the server with the hook (see unusable_exc_hook) and the requests. A (slot 0) and B (slot 1)
// generate 40 tokens each; once both sent 2 tokens C (slot 2, n_c prompt tokens, 4 to generate) is sent and the hook is armed. The end of
// each request is read (its error, or "no result" when the loop ended without one, at most 60 s), then, with wait_end, the end of the
// loop is awaited (at most 10 s). false: the server did not start (a FAIL) or has no draft context (INVALID), both made here
struct ux_requests {
    test_server::result ra, rb, rc;
    int          id_a    = -1;
    int          id_b    = -1;
    int          id_c    = -1;
    bool         started = false; // A and B sent 2 tokens each
    llama_tokens prompt_c;
    json         data_c;
};

static bool ux_run(test_server & srv, const common_params & params, const std::string & name, ux_requests & u, llama_pos n_ab, llama_pos n_c,
        bool wait_end, std::vector<std::string> & lines, bool & log_ok) {
    if (!srv.start(params, [](server_context & ctx) {
            g_ux.ctx_tgt = ctx.get_llama_context();
            g_ux.ctx_dft = ctx.get_llama_context_dft();
            if (g_ux.worker) {
                g_ux.queue = &ctx.get_response_reader().queue_tasks;
                g_ux.queue->on_test_point([](const char * p) {
                    if (strcmp(p, "idle") == 0) {
                        g_ux.n_idle++;
                    }
                });
            }
        })) {
        check(false, name + "the server context loads the model (qwen4exp under --sched-invariant on the CPU: LLAMA_TEST_FLAG=1, LLAMA_TEST_SCHED_ARM=sched-only)");
        return false;
    }
    if (g_ux.ctx_dft == nullptr) {
        srv.stop();
        invalid(name + "the server has no draft context");
        return false;
    }
    const int n_vocab = llama_vocab_n_tokens(srv.vocab);
    log_ok = take_common_log(lines);
    take_records();

    const json data = { { "n_predict", 40 }, { "temperature", 0.0 }, { "cache_prompt", true }, { "ignore_eos", true }, { "stream", true } };
    auto rda = srv.post(0, make_tokens(n_ab, 84, n_vocab), data, {}, &u.id_a);
    auto rdb = srv.post(1, make_tokens(n_ab, 85, n_vocab), data, {}, &u.id_b);
    u.started = test_server::first_token(*rda, u.ra, 2) && test_server::first_token(*rdb, u.rb, 2);
    u.data_c = data;
    u.data_c["n_predict"] = 4;
    u.prompt_c = make_tokens(n_c, 86, n_vocab);
    auto rdc = srv.post(2, u.prompt_c, u.data_c, {}, &u.id_c);
    g_ux.armed = true;

    const auto t_end = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    auto finish = [&](server_response_reader & rd, test_server::result & r) {
        while (!r.ended) {
            test_server::add_next(rd, r, [&]() { return srv.loop_ended.load() || std::chrono::steady_clock::now() >= t_end; });
        }
    };
    finish(*rda, u.ra);
    finish(*rdb, u.rb);
    finish(*rdc, u.rc);
    const auto t_loop = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (wait_end && !srv.loop_ended && std::chrono::steady_clock::now() < t_loop) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    g_ux.armed = false;
    return true;
}

// unusable-exc (kind UX_TARGET), unusable-exc-mirror (UX_MIRROR): see unusable_exc_hook. The target arm of unusable fails its call through a
// returned status, unusable-exc through an exception; the mirror arm of unusable through a returned status, unusable-exc-mirror through an
// exception (caught by the handler of the mirror call, which keeps it for the stop)
static void run_unusable_exc(const common_params & params_in, ux_call kind) {
    const bool        tgt   = kind == UX_TARGET;
    const char *      cname = tgt ? "unusable-exc" : "unusable-exc-mirror";
    const std::string name  = std::string(cname) + ": ";
    const char *      what  = tgt ? k_ux_what : k_ux_what_mir;
    const char *      where = tgt ? "a decode call of the target" : "the MTP mirror of a decode call";
    common_params params = base_params(params_in);
    params.sched_invariant = true;
    params.n_parallel      = 3;
    params.n_ctx           = 512;

    const llama_pos n_ab = 30;
    const llama_pos n_c  = 160;
    unusable_exc_set(kind, true, false, what, n_ab, n_c);

    // the graph results read it when they are made, also the ones made while the server runs: set until the loop is joined
    set_env("LLAMA_GRAPH_RESULT_DEBUG", "1");
    test_server srv;
    ux_requests u;
    std::vector<std::string> lines;
    bool log_ok = false;
    if (!ux_run(srv, params, name, u, n_ab, n_c, true, lines, log_ok)) {
        set_env("LLAMA_GRAPH_RESULT_DEBUG", nullptr);
        return;
    }
    const test_server::result & ra = u.ra;
    const test_server::result & rb = u.rb;
    const test_server::result & rc = u.rc;
    const bool ended = srv.loop_ended.load();
    const int  fired = g_ux.fired.load();
    const std::string err = std::string("the ") + (tgt ? "target" : "draft") + " context is unusable after a failed call, the server stops";
    const bool valid = u.started && fired == 1;
    printf("%s: hook fired %d; A %s, B %s, C %s; loop %s\n", cname, fired, ra.ok ? "ok" : ra.err.c_str(), rb.ok ? "ok" : rb.err.c_str(),
           rc.ok ? "ok" : rc.err.c_str(), !ended ? "running" : srv.loop_threw ? ("ended with: " + srv.loop_err).c_str() : "ended without an exception");
    fflush(stdout);

    // the claims on what the test saw itself come first
    if (valid) {
        check(!ra.ok && ra.err == err && !rb.ok && rb.err == err, name + "A and B, the owners of the call, each end with the error of the stop");
        check(!rc.ok && rc.err == err, name + "C, connected and not in the call (in its prompt), ends with the error of the stop");
        check(ended && srv.loop_threw && srv.loop_err == err + " (" + where + ")", name + "the loop ends with the stop");
    }

    // the next request, after the stop: no result (nothing serves on that context)
    auto rdn = srv.post(0, make_tokens(20, 87, llama_vocab_n_tokens(srv.vocab)), { { "n_predict", 2 }, { "temperature", 0.0 }, { "cache_prompt", false } });
    const auto rn = srv.wait_loop(*rdn, 30);
    printf("%s: the next request: %s\n", cname, rn.ok ? "ok" : rn.err.c_str());
    fflush(stdout);
    if (valid) {
        check(!rn.ok && rn.err == "no result", name + "a next request gets no result");
    }

    // after the loop thread is joined: the memory counter, the contexts and the log
    srv.stop();
    set_env("LLAMA_GRAPH_RESULT_DEBUG", nullptr);
    int         rm_at_poison = -1;
    int         n_rm         = 0;
    llama_pos   pos_c        = -1;
    std::string call;
    {
        std::lock_guard<std::mutex> lock(g_log_mutex);
        rm_at_poison = g_ux.rm_at_poison;
        n_rm         = g_ux.mem ? g_ux.mem->test_seq_rm_calls() : 0;
        pos_c        = g_ux.pos_c;
        call         = g_ux.call;
        if (g_ux.mem) {
            g_ux.mem->test_refuse_seq_rm(0);
        }
        g_ux.mem = nullptr;
    }
    const bool use_tgt = llama_context_usable(g_ux.ctx_tgt);
    const bool use_dft = llama_context_usable(g_ux.ctx_dft);
    log_ok = take_common_log(lines) && log_ok;

    auto n_err = [&](int id, const std::string & what) {
        return count_lines(lines, string_format("task id = %d, error: %s", id, what.c_str()));
    };
    const int n_stop_any = count_lines(lines, "unusable after a failed call, the server stops; errors enqueued for");
    const std::string stop_line = std::string(where) + ": " + err + "; errors enqueued for slots 0 1 2, no reader for slots (none), without an "
        "error: (none) (first exception: " + what + ")";
    printf("%s: the call at the fire:%s; C at %d of its %d prompt rows; removals refused %d (%d when the library logged the unusable "
           "context); target %s, draft %s; error lines A %d, B %d, C %d; stop lines %d (the expected one %d)\n", cname, call.c_str(), pos_c, n_c,
           n_rm, rm_at_poison, use_tgt ? "usable" : "unusable", use_dft ? "usable" : "unusable", n_err(u.id_a, ""), n_err(u.id_b, ""),
           n_err(u.id_c, ""), n_stop_any, count_lines(lines, stop_line));
    fflush(stdout);

    if (!valid || !log_ok || rm_at_poison < 1) {
        invalid(name + string_format("not exercised (A and B started: %s, the hook fired %d times, log read: %s, removals refused when the "
                "library logged the unusable context: %d)", u.started ? "yes" : "no", fired, log_ok ? "yes" : "no", rm_at_poison));
    } else if (tgt) {
        check(!use_tgt && use_dft, name + "the target context is unusable after the failed call, the draft context usable");
        check(n_err(u.id_a, "") == 1 && n_err(u.id_b, "") == 1 && n_err(u.id_c, "") == 1, name + "one error line each for A, B and C");
        check(count_lines(lines, stop_line) == 1 && n_stop_any == 1,
                name + "one stop line, from the target call, naming the slots of A, B and C with their error and the exception of the call as the first one");
        check(count_lines(lines, "decode() failed") == 0 && count_lines(lines, "fails with the other requests of its decode call") == 0,
                name + "no path of a call that threw on a usable context (no \"decode() failed\" line, no slot of the call failed alone)");
        check(n_rm == rm_at_poison, name + "no removal on the memory of the target after the cleanup of the failed call (no slot released or cleared on it)");
    } else {
        check(use_tgt && !use_dft, name + "the draft context is unusable after the failed mirror call, the target context usable");
        check(n_err(u.id_a, "") == 1 && n_err(u.id_b, "") == 1 && n_err(u.id_c, "") == 1, name + "one error line each for A, B and C");
        check(count_lines(lines, stop_line) == 1 && n_stop_any == 1,
                name + "one stop line, from the mirror call, naming the slots of A, B and C with their error and the exception of the mirror call as the first one");
        check(count_lines(lines, "common_speculative_process() failed: " + std::string(what)) == 1 &&
              count_lines(lines, "failed to process speculative batch") == 0 && count_lines(lines, "fails with the other requests of its decode call") == 0,
                name + "the handler of the mirror call took the exception (one line), no path of a mirror call that failed on a usable context");
        check(n_rm == rm_at_poison, name + "no removal on the memory of the draft context after the cleanup of the failed call (no slot released or cleared on it)");
    }
}

// nonstd-exc: arms target, mirror and draft. The hook throws an exception not derived from std::exception (ux_nonstd_exc) out of a
// ubatch of the arm's call of A and B while C is in its prompt; the memories refuse nothing, both contexts stay usable
static void run_nonstd_exc(const common_params & params_in) {
    common_params params = base_params(params_in);
    params.sched_invariant = true;
    params.n_parallel      = 3;
    params.n_ctx           = 512;

    struct arm_t {
        const char * name;
        ux_call      kind;
        const char * err;  // the error of A and B
        const char * line; // the line of the handler of the call
    };
    const arm_t arms[] = {
        { "target", UX_TARGET, "decode() failed: unknown exception",   "decode() failed: unknown exception, off = " },
        { "mirror", UX_MIRROR, "failed to process speculative batch", "common_speculative_process() failed: unknown exception" },
        { "draft",  UX_DRAFT,  "failed to draft",                     "common_speculative_draft() failed: unknown exception" },
    };
    const llama_pos n_ab = 30;
    const llama_pos n_c  = 160;

    for (const auto & arm : arms) {
        const std::string name = string_format("nonstd-exc: %s: ", arm.name);
        unusable_exc_set(arm.kind, false, true, "test log callback: a throw not derived from std::exception", n_ab, n_c);

        set_env("LLAMA_GRAPH_RESULT_DEBUG", "1");
        test_server srv;
        ux_requests u;
        std::vector<std::string> lines;
        bool log_ok = false;
        if (!ux_run(srv, params, name, u, n_ab, n_c, false, lines, log_ok)) {
            set_env("LLAMA_GRAPH_RESULT_DEBUG", nullptr);
            return;
        }
        const bool ended = srv.loop_ended.load();
        const int  fired = g_ux.fired.load();
        const bool valid = u.started && fired == 1;
        printf("nonstd-exc: %s: hook fired %d; A %s, B %s, C %s (%zu tokens); loop %s\n", arm.name, fired, u.ra.ok ? "ok" : u.ra.err.c_str(),
               u.rb.ok ? "ok" : u.rb.err.c_str(), u.rc.ok ? "ok" : u.rc.err.c_str(), u.rc.tokens.size(),
               !ended ? "running" : srv.loop_threw ? ("ended with: " + srv.loop_err).c_str() : "ended without an exception");
        fflush(stdout);

        if (valid) {
            check(!u.ra.ok && u.ra.err == arm.err && !u.rb.ok && u.rb.err == arm.err,
                    name + "A and B, the owners of the call, each end with \"" + arm.err + "\"");
            check(u.rc.ok && u.rc.tokens.size() == 4, name + "C, connected and not in the call (in its prompt), completes with its 4 tokens");
            check(!ended, name + "the loop goes on after the requests ended (no stop, no fatal error)");
        }

        // C's prompt again, alone (no prompt cache): the server serves, and gives the tokens of C
        auto rdn = srv.post(2, u.prompt_c, [&]() { json d = u.data_c; d["cache_prompt"] = false; return d; }());
        const auto rn = srv.wait_loop(*rdn, 60);
        printf("nonstd-exc: %s: C alone afterwards: %s (%zu tokens)\n", arm.name, rn.ok ? "ok" : rn.err.c_str(), rn.tokens.size());
        fflush(stdout);
        if (valid) {
            check(rn.ok && u.rc.ok && rn.tokens == u.rc.tokens, name + "C's prompt alone afterwards completes with the tokens C gave next to the failed call");
        }

        srv.stop();
        set_env("LLAMA_GRAPH_RESULT_DEBUG", nullptr);
        llama_pos   pos_c = -1;
        std::string call;
        {
            std::lock_guard<std::mutex> lock(g_log_mutex);
            pos_c = g_ux.pos_c;
            call  = g_ux.call;
        }
        const bool use_tgt = llama_context_usable(g_ux.ctx_tgt);
        const bool use_dft = llama_context_usable(g_ux.ctx_dft);
        log_ok = take_common_log(lines) && log_ok;

        auto n_err = [&](int id) {
            return count_lines(lines, string_format("task id = %d, error: ", id));
        };
        const int n_line = count_lines(lines, arm.line);
        const int n_step = count_lines(lines, "update_slots: decode() failed") + count_lines(lines, "update_slots: pre_decode() failed") +
                           count_lines(lines, "update_slots: post_decode() failed");
        printf("nonstd-exc: %s: the call at the fire:%s; C at %d of its %d prompt rows; target %s, draft %s; error lines A %d, B %d, C %d; "
               "lines of the handler of the call %d, of a handler of the step %d\n", arm.name, call.c_str(), pos_c, n_c,
               use_tgt ? "usable" : "unusable", use_dft ? "usable" : "unusable", n_err(u.id_a), n_err(u.id_b), n_err(u.id_c), n_line, n_step);
        fflush(stdout);

        if (!valid || !log_ok) {
            invalid(name + string_format("not exercised (A and B started: %s, the hook fired %d times, log read: %s)", u.started ? "yes" : "no",
                    fired, log_ok ? "yes" : "no"));
        } else {
            check(use_tgt && use_dft, name + "the target and the draft context stay usable");
            check(n_err(u.id_a) == 1 && n_err(u.id_b) == 1 && n_err(u.id_c) == 0, name + "one error line each for A and B, none for C");
            check(n_line == 1 && n_step == 0, name + "the handler of the call took the exception (one line \"" + arm.line +
                    "\"), no handler of the whole step (update_slots: decode(), pre_decode(), post_decode())");
        }
    }
}

// dual-exc: arms target-stop, mirror-stop (the memory of the context of the call refuses every removal: that context is unusable) and
// target, mirror (usable contexts). The hook lets a METRICS task of the worker throw (LLAMA_TEST_WORKER_THROW=1), then throws a
// std::exception out of the ubatch of the call: the yield of the call ends with both exceptions
static void run_dual_exc(const common_params & params_in) {
    common_params params = base_params(params_in);
    params.sched_invariant = true;
    params.n_parallel      = 3;
    params.n_ctx           = 512;

    struct arm_t {
        const char * name;
        ux_call      kind;
        bool         stop; // the memory refuses every removal: the context of the call is unusable, the server stops
    };
    const arm_t arms[] = {
        { "target-stop", UX_TARGET, true  },
        { "mirror-stop", UX_MIRROR, true  },
        { "target",      UX_TARGET, false },
        { "mirror",      UX_MIRROR, false },
    };
    const std::string werr = "test hook: a task of the worker throws";
    const llama_pos   n_ab = 30;
    const llama_pos   n_c  = 160;

    for (const auto & arm : arms) {
        const bool        tgt      = arm.kind == UX_TARGET;
        const std::string name     = string_format("dual-exc: %s: ", arm.name);
        const std::string what     = tgt ? k_ux_what : k_ux_what_mir;
        const std::string where    = tgt ? "a decode call of the target" : "the MTP mirror of a decode call";
        const std::string err_stop = std::string("the ") + (tgt ? "target" : "draft") + " context is unusable after a failed call, the server stops";
        const std::string err_ab   = arm.stop ? err_stop : tgt ? "decode() failed: " + what : "failed to process speculative batch";
        const std::string err_c    = arm.stop ? err_stop : "decode() failed: " + werr;
        unusable_exc_set(arm.kind, arm.stop, false, tgt ? k_ux_what : k_ux_what_mir, n_ab, n_c, true);

        set_env("LLAMA_GRAPH_RESULT_DEBUG", "1");
        set_env("LLAMA_TEST_WORKER_THROW", "1");
        test_server srv;
        ux_requests u;
        std::vector<std::string> lines;
        bool log_ok = false;
        const bool run = ux_run(srv, params, name, u, n_ab, n_c, arm.stop, lines, log_ok);
        set_env("LLAMA_TEST_WORKER_THROW", nullptr);
        if (!run) {
            set_env("LLAMA_GRAPH_RESULT_DEBUG", nullptr);
            return;
        }
        const bool ended   = srv.loop_ended.load();
        const int  fired   = g_ux.fired.load();
        const bool stopped = g_ux.worker_stopped.load();
        const bool valid   = u.started && fired == 1 && stopped;
        printf("dual-exc: %s: hook fired %d, the worker stopped before the throw: %s; A %s, B %s, C %s; loop %s\n", arm.name, fired,
               stopped ? "yes" : "no", u.ra.ok ? "ok" : u.ra.err.c_str(), u.rb.ok ? "ok" : u.rb.err.c_str(), u.rc.ok ? "ok" : u.rc.err.c_str(),
               !ended ? "running" : srv.loop_threw ? ("ended with: " + srv.loop_err).c_str() : "ended without an exception");
        fflush(stdout);

        // the claims on what the test saw itself come first
        if (valid) {
            check(!u.ra.ok && u.ra.err == err_ab && !u.rb.ok && u.rb.err == err_ab,
                    name + "A and B, the owners of the call, each end with \"" + err_ab + "\" (the exception of the call is the first one)");
            check(!u.rc.ok && u.rc.err == err_c, name + "C, connected and not in the call (in its prompt), ends with \"" + err_c + "\"" +
                    (arm.stop ? "" : " (the exception of the worker goes on after the errors of the call)"));
            if (arm.stop) {
                check(ended && srv.loop_threw && srv.loop_err == err_stop + " (" + where + ")", name + "the loop ends with the stop of the call");
            } else {
                check(!ended, name + "the loop goes on (no stop, no fatal error)");
            }
        }

        // the next request: after a stop it gets no result; else C's prompt alone (no prompt cache) completes
        auto rdn = arm.stop ?
            srv.post(0, make_tokens(20, 87, llama_vocab_n_tokens(srv.vocab)), { { "n_predict", 2 }, { "temperature", 0.0 }, { "cache_prompt", false } }) :
            srv.post(2, u.prompt_c, [&]() { json d = u.data_c; d["cache_prompt"] = false; return d; }());
        const auto rn = srv.wait_loop(*rdn, arm.stop ? 30 : 60);
        printf("dual-exc: %s: the next request: %s (%zu tokens)\n", arm.name, rn.ok ? "ok" : rn.err.c_str(), rn.tokens.size());
        fflush(stdout);
        if (valid) {
            if (arm.stop) {
                check(!rn.ok && rn.err == "no result", name + "a next request gets no result");
            } else {
                check(rn.ok && rn.tokens.size() == 4, name + "C's prompt alone afterwards completes with its 4 tokens");
            }
        }

        // after the loop thread is joined: the memory counter, the contexts and the log
        srv.stop();
        set_env("LLAMA_GRAPH_RESULT_DEBUG", nullptr);
        int         rm_at_poison = -1;
        int         n_rm         = 0;
        llama_pos   pos_c        = -1;
        std::string call;
        {
            std::lock_guard<std::mutex> lock(g_log_mutex);
            rm_at_poison = g_ux.rm_at_poison;
            n_rm         = g_ux.mem ? g_ux.mem->test_seq_rm_calls() : 0;
            pos_c        = g_ux.pos_c;
            call         = g_ux.call;
            if (g_ux.mem) {
                g_ux.mem->test_refuse_seq_rm(0);
            }
            g_ux.mem = nullptr;
        }
        const bool use_tgt = llama_context_usable(g_ux.ctx_tgt);
        const bool use_dft = llama_context_usable(g_ux.ctx_dft);
        log_ok = take_common_log(lines) && log_ok;

        auto n_err = [&](int id) {
            return count_lines(lines, string_format("task id = %d, error: ", id));
        };
        const int n_wline    = count_lines(lines, "a task of the worker threw while " + where + " failed: " + werr);
        const int n_step     = count_lines(lines, "update_slots: decode() failed: " + werr);
        const int n_stop_any = count_lines(lines, "unusable after a failed call, the server stops; errors enqueued for");
        const std::string stop_line = where + ": " + err_stop + "; errors enqueued for slots 0 1 2, no reader for slots (none), without an "
            "error: (none) (first exception: " + what + ")";
        const std::string call_line = tgt ? "decode() failed: " + what + ", off = " : "common_speculative_process() failed: " + what;
        printf("dual-exc: %s: the call at the fire:%s; C at %d of its %d prompt rows; target %s, draft %s; removals refused %d (%d when the "
               "library logged the unusable context); error lines A %d, B %d, C %d; lines: the worker in the handler of the call %d, the "
               "call %d, the handler of the step %d, stop %d (the expected one %d)\n", arm.name, call.c_str(), pos_c, n_c,
               use_tgt ? "usable" : "unusable", use_dft ? "usable" : "unusable", n_rm, rm_at_poison, n_err(u.id_a), n_err(u.id_b),
               n_err(u.id_c), n_wline, count_lines(lines, call_line), n_step, n_stop_any, count_lines(lines, stop_line));
        fflush(stdout);

        if (!valid || !log_ok || (arm.stop && rm_at_poison < 1)) {
            invalid(name + string_format("not exercised (A and B started: %s, the hook fired %d times, the worker stopped: %s, log read: %s, "
                    "removals refused when the library logged the unusable context: %d)", u.started ? "yes" : "no", fired, stopped ? "yes" : "no",
                    log_ok ? "yes" : "no", rm_at_poison));
            continue;
        }
        check(arm.stop ? (tgt ? !use_tgt && use_dft : use_tgt && !use_dft) : use_tgt && use_dft,
                name + (arm.stop ? std::string("the ") + (tgt ? "target" : "draft") + " context is unusable after the failed call, the other one usable" :
                                   std::string("the target and the draft context stay usable")));
        check(n_err(u.id_a) == 1 && n_err(u.id_b) == 1 && n_err(u.id_c) == 1, name + "one error line each for A, B and C");
        if (arm.stop) {
            check(count_lines(lines, stop_line) == 1 && n_stop_any == 1,
                    name + "one stop line, from " + where + ", naming the slots of A, B and C with their error and the exception of the call as the first one");
            check(n_wline == 1, name + "the handler of the call logged the exception of the worker (one line)");
            check(n_rm == rm_at_poison, name + "no removal on the memory of that context after the cleanup of the failed call (no slot released or cleared on it)");
        } else {
            check(count_lines(lines, call_line) == 1, name + "the handler of the call took its exception (one line \"" + call_line + "\")");
            check(n_wline == 1 && n_step == 1,
                    name + "the exception of the worker: one line of the handler of the call naming it, then one line of the handler of the step (it goes on)");
        }
    }
}

// diag-exc: the arms of dual-exc without and with the task of the worker that throws; every diagnostic of the handler of the call
// that threw throws (LLAMA_TEST_DIAG_THROW, see the case list at the top)
static void run_diag_exc(const common_params & params_in) {
    common_params params = base_params(params_in);
    params.sched_invariant = true;
    params.n_parallel      = 3;
    params.n_ctx           = 512;

    struct arm_t {
        const char * name;
        ux_call      kind;
        bool         stop;   // the memory refuses every removal: the context of the call is unusable, the server stops
        bool         worker; // a task of the worker throws in the same yield, before the call throws
    };
    const arm_t arms[] = {
        { "target-stop",        UX_TARGET, true,  false },
        { "mirror-stop",        UX_MIRROR, true,  false },
        { "target",             UX_TARGET, false, false },
        { "mirror",             UX_MIRROR, false, false },
        { "target-stop-worker", UX_TARGET, true,  true  },
        { "mirror-stop-worker", UX_MIRROR, true,  true  },
        { "target-worker",      UX_TARGET, false, true  },
        { "mirror-worker",      UX_MIRROR, false, true  },
    };
    const char * only = getenv("LLAMA_TEST_SCHED_DIAG");
    if (only != nullptr && std::none_of(std::begin(arms), std::end(arms), [&](const arm_t & a) { return strcmp(a.name, only) == 0; })) {
        check(false, string_format("diag-exc: LLAMA_TEST_SCHED_DIAG=%s is not an arm of the case", only));
        return;
    }
    const std::string werr = "test hook: a task of the worker throws";
    const llama_pos   n_ab = 30;
    const llama_pos   n_c  = 160;

    for (const auto & arm : arms) {
        if (only != nullptr && strcmp(only, arm.name) != 0) {
            continue;
        }
        const bool        tgt      = arm.kind == UX_TARGET;
        const std::string name     = string_format("diag-exc: %s: ", arm.name);
        const char *      call_s   = tgt ? "target" : "mirror";
        const std::string what     = tgt ? k_ux_what : k_ux_what_mir;
        const std::string where    = tgt ? "a decode call of the target" : "the MTP mirror of a decode call";
        const std::string err_stop = std::string("the ") + (tgt ? "target" : "draft") + " context is unusable after a failed call, the server stops";
        // the text of the error of a target call could not be made: its fixed text
        const std::string err_ab   = arm.stop ? err_stop : tgt ? "decode() failed" : "failed to process speculative batch";
        const std::string err_c    = arm.stop ? err_stop : "decode() failed: " + werr;
        unusable_exc_set(arm.kind, arm.stop, false, tgt ? k_ux_what : k_ux_what_mir, n_ab, n_c, arm.worker);

        set_env("LLAMA_GRAPH_RESULT_DEBUG", "1");
        set_env("LLAMA_TEST_DIAG_THROW", call_s);
        set_env("LLAMA_TEST_WORKER_THROW", arm.worker ? "1" : nullptr);
        test_server srv;
        ux_requests u;
        std::vector<std::string> lines;
        bool log_ok = false;
        const bool run = ux_run(srv, params, name, u, n_ab, n_c, arm.stop, lines, log_ok);
        set_env("LLAMA_TEST_DIAG_THROW", nullptr);
        set_env("LLAMA_TEST_WORKER_THROW", nullptr);
        if (!run) {
            set_env("LLAMA_GRAPH_RESULT_DEBUG", nullptr);
            return;
        }
        // the lines of the load (ux_run took them): the hooks were read
        const bool hooks_read = count_lines(lines, std::string("LLAMA_TEST_DIAG_THROW=") + call_s) == 1 &&
                                count_lines(lines, "is not target or mirror, ignored") == 0 &&
                                (!arm.worker || count_lines(lines, "LLAMA_TEST_WORKER_THROW=1") == 1);
        const bool ended   = srv.loop_ended.load();
        const int  fired   = g_ux.fired.load();
        const bool stopped = g_ux.worker_stopped.load();
        const bool valid   = u.started && fired == 1 && (!arm.worker || stopped) && hooks_read;
        printf("diag-exc: %s: hooks read: %s, hook fired %d, the worker stopped before the throw: %s; A %s, B %s, C %s (%zu tokens); loop %s\n",
               arm.name, hooks_read ? "yes" : "no", fired, !arm.worker ? "(no worker throw)" : stopped ? "yes" : "no",
               u.ra.ok ? "ok" : u.ra.err.c_str(), u.rb.ok ? "ok" : u.rb.err.c_str(), u.rc.ok ? "ok" : u.rc.err.c_str(), u.rc.tokens.size(),
               !ended ? "running" : srv.loop_threw ? ("ended with: " + srv.loop_err).c_str() : "ended without an exception");
        fflush(stdout);

        // the claims on what the test saw itself come first
        if (valid) {
            check(!u.ra.ok && u.ra.err == err_ab && !u.rb.ok && u.rb.err == err_ab,
                    name + "A and B, the owners of the call, each end with \"" + err_ab + "\" (the call failed)");
            if (arm.stop || arm.worker) {
                check(!u.rc.ok && u.rc.err == err_c, name + "C, connected and not in the call (in its prompt), ends with \"" + err_c + "\"");
            } else {
                check(u.rc.ok && u.rc.tokens.size() == 4, name + "C, connected and not in the call (in its prompt), completes with its 4 tokens");
            }
            if (arm.stop) {
                check(ended && srv.loop_threw && srv.loop_err == err_stop + " (" + where + ")", name + "the loop ends with the stop of the call");
            } else {
                check(!ended, name + "the loop goes on (no stop, no fatal error)");
            }
        }

        // the next request: after a stop it gets no result; else C's prompt alone (no prompt cache) completes
        auto rdn = arm.stop ?
            srv.post(0, make_tokens(20, 87, llama_vocab_n_tokens(srv.vocab)), { { "n_predict", 2 }, { "temperature", 0.0 }, { "cache_prompt", false } }) :
            srv.post(2, u.prompt_c, [&]() { json d = u.data_c; d["cache_prompt"] = false; return d; }());
        const auto rn = srv.wait_loop(*rdn, arm.stop ? 30 : 60);
        printf("diag-exc: %s: the next request: %s (%zu tokens)\n", arm.name, rn.ok ? "ok" : rn.err.c_str(), rn.tokens.size());
        fflush(stdout);
        if (valid) {
            if (arm.stop) {
                check(!rn.ok && rn.err == "no result", name + "a next request gets no result");
            } else {
                check(rn.ok && rn.tokens.size() == 4, name + "C's prompt alone afterwards completes with its 4 tokens");
            }
        }

        // after the loop thread is joined: the memory counter, the decode calls after the throw, the contexts and the log
        srv.stop();
        set_env("LLAMA_GRAPH_RESULT_DEBUG", nullptr);
        int         rm_at_poison = -1;
        int         n_rm         = 0;
        llama_pos   pos_c        = -1;
        std::string call;
        int         n_ab_after   = 0;
        {
            std::lock_guard<std::mutex> lock(g_log_mutex);
            rm_at_poison = g_ux.rm_at_poison;
            n_rm         = g_ux.mem ? g_ux.mem->test_seq_rm_calls() : 0;
            pos_c        = g_ux.pos_c;
            call         = g_ux.call;
            if (g_ux.mem) {
                g_ux.mem->test_refuse_seq_rm(0);
            }
            g_ux.mem = nullptr;
            for (size_t i = g_ux.rec_fire; i < g_ubatches.size(); i++) {
                const ub_rec & r = g_ubatches[i];
                n_ab_after += r.input && std::any_of(r.rows.begin(), r.rows.end(), [](const ub_row & w) { return w.seq == 0 || w.seq == 1; });
            }
        }
        take_records();
        const bool use_tgt = llama_context_usable(g_ux.ctx_tgt);
        const bool use_dft = llama_context_usable(g_ux.ctx_dft);
        log_ok = take_common_log(lines) && log_ok;

        auto n_err = [&](int id) {
            return count_lines(lines, string_format("task id = %d, error: ", id));
        };
        auto first_line = [&](const std::string & key) {
            for (size_t i = 0; i < lines.size(); i++) {
                if (lines[i].find(key) != std::string::npos) {
                    return (int) i;
                }
            }
            return -1;
        };
        const std::string diag_line = std::string("LLAMA_TEST_DIAG_THROW: a diagnostic of the handler of the ") + call_s + " call throws";
        const int n_diag     = count_lines(lines, diag_line);
        const int n_wline    = count_lines(lines, "a task of the worker threw while " + where + " failed: ");
        const std::string call_line = tgt ? "decode() failed: " + what + ", off = " : "common_speculative_process() failed: ";
        const int n_call     = count_lines(lines, call_line);
        const int n_fail     = count_lines(lines, "this request fails with the other requests of its decode call");
        const int n_step     = count_lines(lines, "update_slots: decode() failed: " + werr);
        const int n_step_any = count_lines(lines, "update_slots: decode() failed") + count_lines(lines, "update_slots: pre_decode() failed") +
                               count_lines(lines, "update_slots: post_decode() failed");
        const int n_stop_any = count_lines(lines, "unusable after a failed call, the server stops; errors enqueued for");
        const std::string stop_line = where + ": " + err_stop + "; errors enqueued for slots 0 1 2, no reader for slots (none), without an "
            "error: (none) (first exception: " + what + ")";
        const int i_stop     = first_line(stop_line);
        const int i_diag     = first_line(diag_line);
        printf("diag-exc: %s: the call at the fire:%s; C at %d of its %d prompt rows; target %s, draft %s; removals refused %d (%d when the "
               "library logged the unusable context); decode calls with a row of A or B after the throw %d; error lines A %d, B %d, C %d; "
               "lines: the hook threw %d, the call %d, the worker %d, the requests of the call %d, the handler of the step %d (with the "
               "worker's exception %d), stop %d (the expected one %d, at %d; the first throw of the hook at %d)\n", arm.name, call.c_str(),
               pos_c, n_c, use_tgt ? "usable" : "unusable", use_dft ? "usable" : "unusable", n_rm, rm_at_poison, n_ab_after, n_err(u.id_a),
               n_err(u.id_b), n_err(u.id_c), n_diag, n_call, n_wline, n_fail, n_step_any, n_step, n_stop_any, count_lines(lines, stop_line),
               i_stop, i_diag);
        fflush(stdout);

        if (!valid || !log_ok || (arm.stop && rm_at_poison < 1)) {
            invalid(name + string_format("not exercised (A and B started: %s, the hooks read: %s, the hook fired %d times, the worker stopped: "
                    "%s, log read: %s, removals refused when the library logged the unusable context: %d)", u.started ? "yes" : "no",
                    hooks_read ? "yes" : "no", fired, !arm.worker ? "(no worker throw)" : stopped ? "yes" : "no", log_ok ? "yes" : "no",
                    rm_at_poison));
            continue;
        }
        check(arm.stop ? (tgt ? !use_tgt && use_dft : use_tgt && !use_dft) : use_tgt && use_dft,
                name + (arm.stop ? std::string("the ") + (tgt ? "target" : "draft") + " context is unusable after the failed call, the other one usable" :
                                   std::string("the target and the draft context stay usable")));
        check(n_err(u.id_a) == 1 && n_err(u.id_b) == 1 && n_err(u.id_c) == (arm.stop || arm.worker ? 1 : 0),
                name + "one error line each for A and B" + (arm.stop || arm.worker ? " and C" : ", none for C"));
        check(n_ab_after == 0, name + "no decode call after the throw holds a row of A or B (the failed call is not taken as a success)");
        check(n_call == 0 && n_wline == 0 && (tgt && arm.stop && !arm.worker ? n_diag == 0 : n_diag >= 1),
                name + (tgt && arm.stop && !arm.worker ? "no diagnostic of the handler of the call before the stop (no line of the call, no hook throw)" :
                        "the diagnostics of the handler of the call threw (the hook) and were dropped: no line of the call, none naming the "
                        "exception of the worker"));
        if (arm.stop) {
            check(count_lines(lines, stop_line) == 1 && n_stop_any == 1,
                    name + "one stop line, from " + where + ", naming the slots of A, B and C with their error and the exception of the call as the first one");
            check(i_stop >= 0 && (i_diag < 0 || i_diag > i_stop), name + "the stop line comes before any diagnostic of the handler of the call");
            check(n_rm == rm_at_poison, name + "no removal on the memory of that context after the cleanup of the failed call (no slot released or cleared on it)");
        } else {
            check(n_fail == 2, name + "A and B end as the requests of the failed call (two lines \"this request fails with the other requests of its decode call\")");
            if (arm.worker) {
                check(n_step == 1 && n_step_any == 1, name + "the exception of the worker goes on to the handler of the step (one line naming it)");
            } else {
                check(n_step_any == 0, name + "no line of a handler of the whole step (update_slots: decode(), pre_decode(), post_decode())");
            }
        }
    }
}

// abort-evict: the abort callback of the target stops the ubatch that gives B (seq 2) a row at position 16 or later; it keeps the
// last position of A (seq 1) at that moment
static std::atomic<bool> g_ae_armed(false);
static std::atomic<int>  g_ae_fired(0);
static std::atomic<int>  g_ae_pos_a(-1);
static llama_context *   g_ae_ctx = nullptr;

static bool abort_ae(void * /*data*/) {
    if (!g_ae_armed || llama_memory_seq_pos_max(llama_get_memory(g_ae_ctx), 2) < 16) {
        return false;
    }
    g_ae_armed = false;
    g_ae_pos_a = llama_memory_seq_pos_max(llama_get_memory(g_ae_ctx), 1);
    g_ae_fired++;
    return true;
}

static void run_abort_evict(const common_params & params_in) {
    // --sched-invariant: without it an aborted call ends every request of the server with "Decode aborted." (no request is kept to check)
    common_params params = base_params(params_in);
    params.sched_invariant   = true;
    params.n_parallel        = 3;
    params.n_ctx             = 512;
    params.cache_ram_mib     = 64;
    params.slot_select_reuse = true;

    auto data_n = [](int n, bool stream, bool cache) {
        return json { { "n_predict", n }, { "temperature", 0.0 }, { "cache_prompt", cache }, { "ignore_eos", true }, { "stream", stream },
            { "return_tokens", true } };
    };
    llama_tokens pk, pa, pb;
    {
        llama_model_params mparams = llama_model_default_params();
        mparams.vocab_only = true;
        llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mparams);
        if (model == nullptr) {
            check(false, "abort-evict: the vocabulary of the model loads");
            return;
        }
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        llama_model_free(model);
        pk = make_tokens(40, 91, n_vocab);
        pa = make_tokens(30, 92, n_vocab);
        pb = make_tokens(70, 93, n_vocab);
    }

    // a request alone, in a server of its own (no prompt cache)
    auto alone = [&](int slot, const llama_tokens & prompt, int n, llama_tokens & tokens) {
        common_params pp = params;
        pp.cache_ram_mib = 0;
        test_server srv;
        if (!srv.start(pp)) {
            return false;
        }
        auto rd = srv.post(slot, prompt, data_n(n, false, false));
        const auto r = test_server::wait(*rd);
        tokens = r.tokens;
        srv.stop();
        return r.ok && (int) tokens.size() == n;
    };

    test_server srv;
    if (!srv.start(params, [](server_context & ctx) {
            g_ae_ctx = ctx.get_llama_context();
            llama_set_abort_callback(g_ae_ctx, abort_ae, nullptr);
        })) {
        check(false, "abort-evict: the server context loads the model");
        return;
    }
    std::vector<std::string> lines;
    bool log_ok = take_common_log(lines);
    g_ae_fired = 0;
    g_ae_pos_a = -1;

    auto rdk = srv.post(0, pk, data_n(4, false, true));
    const auto rk = test_server::wait(*rdk, {}, 300);
    auto rda = srv.post(1, pa, data_n(30, true, true));
    test_server::result ra;
    const bool a_gen = test_server::first_token(*rda, ra, 1);
    g_ae_armed = true; // before B is posted: seq 2 has no row yet
    auto rdb = srv.post(2, pb, data_n(4, false, true));
    const auto rb = test_server::wait(*rdb, {}, 300);
    ra = test_server::wait(*rda, ra, 300);
    g_ae_armed = false;
    log_ok = take_common_log(lines) && log_ok;

    // K's next request: the idle state of A is saved when it starts, K's state comes from the prompt cache
    llama_tokens pk2 = pk;
    pk2.insert(pk2.end(), rk.tokens.begin(), rk.tokens.end());
    const llama_tokens add = make_tokens(4, 94, llama_vocab_n_tokens(srv.vocab));
    pk2.insert(pk2.end(), add.begin(), add.end());
    auto rdk2 = srv.post(0, pk2, data_n(4, false, true));
    const auto rk2 = test_server::wait(*rdk2, {}, 300);
    std::vector<std::string> lk;
    const bool log_ok_k = take_common_log(lk);
    int n_saved_a = 0;
    int n_saved_b = 0;
    for (const auto & l : lk) {
        n_saved_a += l.find("__TEST_TAG_CACHE_IDLE_SLOT__") != std::string::npos && l.find(" id  1 | ") != std::string::npos;
        n_saved_b += l.find("__TEST_TAG_CACHE_IDLE_SLOT__") != std::string::npos && l.find(" id  2 | ") != std::string::npos;
    }
    const int n_saved_any = count_lines(lk, "__TEST_TAG_CACHE_IDLE_SLOT__");
    std::vector<std::pair<int, int>> loads_k;
    const bool loads_k_ok = cache_loads(lk, loads_k);
    const int n_kept = (int) (pk.size() + rk.tokens.size()) - 1;

    // A was active when the abort fired (after B started: B had a row at 16 or later): A's last position then is before the last one A
    // decodes when it completes (its prompt and all but the last of its 30 tokens) - whatever the outcome of A, which is judged below
    const int pos_a_end = (int) pa.size() + 30 - 2;
    const bool a_active = g_ae_pos_a >= 0 && g_ae_pos_a < pos_a_end;
    printf("abort-evict: K %s, A %s (%zu tokens), B %s; the abort fired %d (A at position %d of its last %d); at K's next request: idle "
           "saves %d (slot 1 %d, slot 2 %d), loads %zu, K's next request %s with %d cached\n", rk.ok ? "ok" : rk.err.c_str(),
           ra.ok ? "ok" : ra.err.c_str(), ra.tokens.size(), rb.ok ? "ok" : rb.err.c_str(), g_ae_fired.load(), g_ae_pos_a.load(), pos_a_end,
           n_saved_any, n_saved_a, n_saved_b, loads_k.size(), rk2.ok ? "ok" : rk2.err.c_str(), rk2.n_cache);
    fflush(stdout);

    const bool valid = rk.ok && a_gen && g_ae_fired == 1 && a_active;
    if (!valid) {
        invalid(string_format("abort-evict: not exercised (K completed: %s, A generated: %s, A active when the abort fired: %s, the abort fired %d times)",
                rk.ok ? "yes" : "no", a_gen ? "yes" : "no", a_active ? "yes" : "no", g_ae_fired.load()));
    } else {
        check(!rb.ok && rb.err == "Decode aborted.", "abort-evict: B, the owner of the aborted call, ends with \"Decode aborted.\"");
        if (!log_ok_k) {
            invalid("abort-evict: the common log of K's next request was not read up to its marker: the saves are not judged");
        } else {
            check(n_saved_a == 1 && n_saved_b == 0 && n_saved_any == 1,
                    "abort-evict: K's next request saves the idle state of A (slot 1) to the prompt cache, nothing of B (slot 2)");
        }
        if (!log_ok_k || !loads_k_ok) {
            invalid("abort-evict: the load lines of K's next request were not read or not in the form of the server's line: the load is not judged");
        } else {
            check(rk2.ok && loads_k == std::vector<std::pair<int, int>>({ { rk2.id_slot, n_kept } }),
                    string_format("abort-evict: K's next request loads K's state (%d tokens) from the prompt cache", n_kept));
        }
    }

    // B's next request: no state of B is loaded
    auto rdb2 = srv.post(2, pb, data_n(4, false, true));
    const auto rb2 = test_server::wait(*rdb2, {}, 300);
    std::vector<std::string> lb;
    const bool log_ok_b = take_common_log(lb);
    std::vector<std::pair<int, int>> loads_b;
    const bool loads_b_ok = cache_loads(lb, loads_b);
    printf("abort-evict: B's next request %s with %d cached, loads %zu\n", rb2.ok ? "ok" : rb2.err.c_str(), rb2.n_cache, loads_b.size());
    fflush(stdout);
    srv.stop();

    llama_tokens tok_a, tok_k2, tok_b2;
    const bool refs = alone(1, pa, 30, tok_a) && alone(0, pk2, 4, tok_k2) && alone(2, pb, 4, tok_b2);
    if (!refs) {
        invalid("abort-evict: the requests alone did not complete: the token checks are not judged");
    } else if (valid) {
        check(ra.ok && ra.tokens == tok_a, "abort-evict: A, not in the aborted call, completes with the tokens of A alone");
        check(rk2.ok && rk2.tokens == tok_k2, "abort-evict: K's next request gives the tokens of that request alone");
        check(rb2.ok && rb2.n_cache == 0 && rb2.tokens == tok_b2, "abort-evict: B's next request has 0 cached and gives the tokens of B alone");
        if (!log_ok_b || !loads_b_ok) {
            invalid("abort-evict: the common log of B's next request was not read up to its marker or its load lines not in the form of the "
                    "server's line: its load is not judged");
        } else {
            check(loads_b.empty(), "abort-evict: B's next request loads no state (no load line)");
        }
    }
}

// group-dnp: the dependent non-participant of a failed draft call (n_cmpl 2), next to an unrelated live request
static void run_group_dnp(const common_params & params_in) {
    common_params params = base_params(params_in);
    params.n_parallel = 3;
    params.n_ctx      = 512;

    const char * flag = getenv("LLAMA_TEST_FLAG");
    if (flag == nullptr || strcmp(flag, "1") != 0) {
        check(false, "group-dnp: LLAMA_TEST_FLAG=1 (the hooks need it)");
        return;
    }
    const json dc = { { "n_predict", 40 }, { "temperature", 0.0 }, { "cache_prompt", false }, { "ignore_eos", true }, { "stream", true },
                      { "return_tokens", true } };
    const json dp = { { "n_predict", 16 }, { "temperature", 0.0 }, { "cache_prompt", false }, { "ignore_eos", true }, { "n_cmpl", 2 } };

    // C alone (no hook: at temperature 0 the tokens do not depend on the drafts)
    llama_tokens pc, pp, tok_c;
    {
        test_server srv;
        if (!srv.start(params)) {
            check(false, "group-dnp: the server context loads the model");
            return;
        }
        const int n_vocab = llama_vocab_n_tokens(srv.vocab);
        pc = make_tokens(30, 101, n_vocab);
        pp = make_tokens(30, 102, n_vocab);
        auto rd = srv.post(0, pc, dc);
        const auto r = test_server::wait(*rd, {}, 300);
        tok_c = r.tokens;
        srv.stop();
        if (!r.ok || tok_c.size() != 40) {
            invalid("group-dnp: C alone did not complete: nothing is judged");
            return;
        }
    }

    int n_inel = 0, n_inv = 0;
    bool judged = false;
    for (int attempt = 1; attempt <= 4 && !judged; attempt++) {
        set_env("LLAMA_TEST_DRAFT_PMIN", "0:0,2:0");
        set_env("LLAMA_TEST_DRAFT_FAIL", "1:1");
        test_server srv;
        const bool loaded = srv.start(params);
        set_env("LLAMA_TEST_DRAFT_PMIN", nullptr);
        set_env("LLAMA_TEST_DRAFT_FAIL", nullptr);
        if (!loaded) {
            check(false, "group-dnp: the server context loads the model");
            return;
        }
        std::vector<std::string> lines;
        bool log_ok = take_common_log(lines);

        int id_c = -1;
        auto rdc = srv.post(0, pc, dc, {}, &id_c);
        test_server::result rc;
        const bool c_gen = test_server::first_token(*rdc, rc, 1);

        // P and its child Q, one reader each (an error of one does not unregister the other)
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        std::unique_ptr<server_response_reader> rdp(new server_response_reader(srv.ctx.get_response_reader()));
        std::unique_ptr<server_response_reader> rdq(new server_response_reader(srv.ctx.get_response_reader()));
        task.id      = rdp->get_new_id();
        task.id_slot = 1;
        task.index   = 0;
        task.tokens  = server_tokens(pp, false);
        task.params  = server_schema::eval_llama_cmpl_schema(srv.vocab, srv.params, srv.logit_bias_eog, dp);
        task.params.message_spans.add(COMMON_CHAT_ROLE_USER, 0, pp.size());
        task.add_child(task.id, rdq->get_new_id());
        task.child_tasks.back().index = 1;
        const int id_p = task.id;
        const int id_q = task.child_tasks.back().id;
        rdp->id_tasks.insert(id_p);
        rdp->states.push_back(task_result_state());
        rdp->queue_results.add_waiting_task_id(id_p);
        rdq->id_tasks.insert(id_q);
        rdq->states.resize(2); // the child's results have index 1
        rdq->queue_results.add_waiting_task_id(id_q);
        std::vector<server_task> tasks;
        tasks.push_back(std::move(task));
        rdp->queue_tasks.post(std::move(tasks));

        const auto rp = test_server::wait(*rdp, {}, 300);
        const auto rq = test_server::wait(*rdq, {}, 300);
        rc = test_server::wait(*rdc, rc, 300);
        srv.stop();
        log_ok = take_common_log(lines) && log_ok;

        const int n_hook = count_lines(lines, "LLAMA_TEST_DRAFT_FAIL: the draft decode call at step 1");
        int n_p1 = 0; // the failed call held sequence 1 only: the line ends with "sequences 1"
        for (const auto & l : lines) {
            const std::string k = "the draft decode call at step 1 returned -1: no proposal for sequences 1";
            n_p1 += l.size() >= k.size() && l.compare(l.size() - k.size(), k.size(), k) == 0;
        }
        auto n_err = [&](int id, const std::string & what) {
            return count_lines(lines, string_format("task id = %d, error: %s", id, what.c_str()));
        };
        const int n_exit_c = count_lines(lines, "LLAMA_TEST_DRAFT_PMIN: seq 0 takes the p-min exit at draft step 0");
        const int n_exit_q = count_lines(lines, "LLAMA_TEST_DRAFT_PMIN: seq 2 takes the p-min exit at draft step 0");
        const char * rec = !log_ok ? "INVALID (the log was not read up to its marker)" : !c_gen ? "INVALID (C did not generate before P)" :
                           n_hook == 1 && n_p1 == 1 ? "JUDGED" : n_hook == 0 ? "INELIGIBLE (the hook did not fire)" :
                           "INVALID (the hook did not fire once on a call of P alone)";
        printf("group-dnp: attempt %d: %s; C %s (%zu tokens), P %s, Q %s; error lines C %d, P %d, Q %d; hook %d, call of P alone %d; p-min exits C %d, Q %d\n",
                attempt, rec, rc.ok ? "ok" : rc.err.c_str(), rc.tokens.size(), rp.ok ? "ok" : rp.err.c_str(), rq.ok ? "ok" : rq.err.c_str(),
                n_err(id_c, ""), n_err(id_p, ""), n_err(id_q, ""), n_hook, n_p1, n_exit_c, n_exit_q);
        fflush(stdout);
        if (strncmp(rec, "JUDGED", 6) != 0) {
            n_inel += strncmp(rec, "INELIGIBLE", 10) == 0;
            n_inv  += strncmp(rec, "INVALID", 7) == 0;
            continue;
        }
        judged = true;
        check(!rp.ok && rp.err == "failed to draft" && n_err(id_p, "") == 1, "group-dnp: P, the owner of the failed call, ends with one error \"failed to draft\"");
        check(!rq.ok && rq.err == "failed to draft" && n_err(id_q, "") == 1,
                "group-dnp: Q, in P's group and not in the call (its draft ended at step 0), ends with one error \"failed to draft\"");
        check(count_lines(lines, "a request of its n_cmpl group failed in a draft decode call, it fails with it") == 1 &&
              count_lines(lines, "a draft decode call of this request failed, it fails with the other requests of that call") == 1,
                "group-dnp: the server names P as the owner of the call and Q as a member of its group, once each");
        check(rc.ok && rc.tokens == tok_c && n_err(id_c, "") == 0, "group-dnp: C, not in the call and not in the group, completes with the tokens of C alone");
        check(n_exit_c >= 1 && n_exit_q >= 1, "group-dnp: the drafts of C and Q end at step 0 (the forced p-min exits ran)");
    }
    if (!judged) {
        invalid(string_format("group-dnp: no attempt of 4 with its hook fired once on a call of P alone (%d ineligible, %d invalid): not exercised", n_inel, n_inv));
    }
}

// capacity: an idle state next to a new request in the test shape
static void run_capacity(const common_params & params_in) {
    common_params params = base_params(params_in);
    params.cache_ram_mib     = 64;
    params.slot_select_reuse = true; // a cleared idle slot goes to the prompt cache

    test_server srv;
    if (!srv.start(params)) {
        check(false, "capacity: the server context loads the model");
        return;
    }
    const int n_vocab = llama_vocab_n_tokens(srv.vocab);
    llama_context * ctx = srv.ctx.get_llama_context();
    llama_memory_t mem = llama_get_memory(ctx);

    take_records();
    std::vector<std::string> lines;
    bool log_ok = take_common_log(lines);
    const llama_tokens pk = make_tokens(100, 41, n_vocab);
    const json data_k = { { "n_predict", 4 }, { "temperature", 0.0 }, { "cache_prompt", true }, { "ignore_eos", true }, { "return_tokens", true } };
    auto rdk = srv.post(0, pk, data_k);
    const auto rk = test_server::wait(*rdk);
    // the end position of K + 1: on the hybrid memory the smaller end of its two memories, not a count of cells
    const int n_k = (int) llama_memory_seq_pos_max(mem, 0) + 1;

    // B's prompt would leave one free cell next to K's state
    const int n_cells = (int) llama_n_ctx(ctx);
    const int n_b     = n_cells - n_k - 1;
    check(rk.ok && rk.tokens.size() == 4 && rk.n_gen == 4 && rk.n_draft > 0 && n_k > 100 && n_b > 32 && n_b < n_cells,
            string_format("capacity: K completes its 4 tokens with drafts and keeps its state (end position + 1: %d), B's prompt (%d tokens) is valid", n_k, n_b));
    if (!(n_b > 32 && n_b < n_cells)) {
        srv.stop();
        return;
    }
    const json data_b = { { "n_predict", 20 }, { "temperature", 0.0 }, { "cache_prompt", true }, { "ignore_eos", true }, { "stream", true },
                          { "return_tokens", true } };
    auto rdb = srv.post(1, make_tokens(n_b, 42, n_vocab), data_b);
    const auto rb = test_server::wait(*rdb);
    const int n_k_after = (int) llama_memory_seq_pos_max(mem, 0) + 1;
    const auto recs  = take_records();
    const auto fc    = failed_calls(recs);
    log_ok = take_common_log(lines) && log_ok;
    // the input records with a row of B (seq 1)
    int n_in_dft = 0;
    int n_in_tgt = 0;
    for (const auto & r : recs) {
        const bool of_b = r.input && std::any_of(r.rows.begin(), r.rows.end(), [](const ub_row & row) { return row.seq == 1; });
        n_in_dft += of_b && r.draft;
        n_in_tgt += of_b && !r.draft;
    }
    // the save of slot 0 (K) when B starts
    int n_saved = 0;
    for (const auto & l : lines) {
        n_saved += l.find("__TEST_TAG_CACHE_IDLE_SLOT__") != std::string::npos && l.find(" id  0 | ") != std::string::npos;
    }
    const int n_saved_any = count_lines(lines, "__TEST_TAG_CACHE_IDLE_SLOT__");

    // K's next request: its state comes back from the prompt cache
    llama_tokens next = pk;
    next.insert(next.end(), rk.tokens.begin(), rk.tokens.end());
    const llama_tokens add = make_tokens(4, 43, n_vocab);
    next.insert(next.end(), add.begin(), add.end());
    auto rdn = srv.post(-1, next, { { "n_predict", 1 }, { "temperature", 0.0 }, { "cache_prompt", true } });
    const auto rn = test_server::wait(*rdn);
    const int n_kept = (int) (pk.size() + rk.tokens.size()) - 1;
    std::vector<std::string> ln;
    const bool log_ok_n = take_common_log(ln);
    std::vector<std::pair<int, int>> loads;
    const bool loads_ok = cache_loads(ln, loads);

    printf("capacity: cache %d cells, K %s (%zu tokens, end %d), B %s (%d prompt tokens, %zu tokens, %" PRId64 " drafted); input records: %d draft, "
            "%d target; the calls that found no room: %s; idle slots saved %d; K's end after B: %d; K's next request: %d cached\n", n_cells,
            rk.ok ? "ok" : rk.err.c_str(), rk.tokens.size(), n_k, rb.ok ? "ok" : rb.err.c_str(), n_b, rb.tokens.size(), rb.n_draft, n_in_dft, n_in_tgt,
            join(fc).c_str(), n_saved, n_k_after, rn.n_cache);
    if (!log_ok) {
        invalid("capacity: the common log of B was not read up to its marker: the save is not judged");
    } else {
        check(n_saved == 1 && n_saved_any == 1, "capacity: starting B saves K's idle state (slot 0) to the prompt cache (one save, no other)");
    }
    check(n_k_after == 0, string_format("capacity: K's state is cleared from the memory when B starts (end position + 1 after B: %d)", n_k_after));
    check(n_in_dft > 0 && n_in_tgt > 0 && fc.empty(), "capacity: the draft and target calls with rows of B are recorded, none finds no room");
    check(rb.ok && rb.tokens.size() == 20 && rb.n_gen == 20 && rb.n_draft > 0, "capacity: B completes its 20 tokens with drafts");
    check(rn.ok && rn.n_cache >= n_kept, string_format("capacity: K's next request reuses its state from the prompt cache: %d tokens (got %d)", n_kept, rn.n_cache));
    if (!log_ok_n) {
        invalid("capacity: the common log of K's next request was not read up to its marker: the load is not judged");
    } else if (!loads_ok) {
        invalid("capacity: a load line of K's next request does not have the form of the server's line: the load is not judged");
    } else {
        check(loads == std::vector<std::pair<int, int>>({ { rn.id_slot, n_kept } }),
                string_format("capacity: K's next request loads one state of %d tokens from the prompt cache into its slot", n_kept));
    }

    srv.stop();
}

// the server messages (common log) written since the last call, from the file that main() gives the common log
static std::string g_srv_log_path;
static std::streamoff g_srv_log_off = 0;

// the server messages written since the last call, read up to a marker line: the marker goes through the same common log, whose worker
// writes in FIFO order, so the file has every message logged before it once the marker is there (a producer boundary; no flush, no
// polling for a quiet file). Call it only at an arm boundary: before a server starts, after a start that failed (no server thread), or
// after stop(). A file that cannot be read, or no marker within 30 s of reading (the time of stop() and of writing the messages is not
// counted in it), ends the whole run INVALID (exit code 2, no count line): an absent message is never taken from a file that was not read
// to its marker. A check that failed before keeps the run a FAIL (exit code 1).
static int g_srv_log_n_marker = 0;

// the file of the server messages while a replay, witness or busy case runs: set by the case, cleared and removed at its end (see clog_case)
struct srv_log_case {
    srv_log_case() {
        const char * tmp = getenv("TMPDIR");
        g_srv_log_path = std::string(tmp && tmp[0] ? tmp : "/tmp") + "/test-server-sched-" + std::to_string(getpid()) + ".log";
        g_srv_log_off  = 0;
        common_log_set_file(common_log_main(), g_srv_log_path.c_str());
    }

    ~srv_log_case() {
        common_log_set_file(common_log_main(), nullptr);
        unlink(g_srv_log_path.c_str());
    }
};

static std::vector<std::string> srv_log_lines() {
    const std::string marker = "test-server-sched: end of arm messages " + std::to_string(getpid()) + "." + std::to_string(++g_srv_log_n_marker);
    LOG_INF("%s\n", marker.c_str());
    const char * why = "no marker line within 30 s";
    for (int i = 0; i < 300; ++i) {
        std::ifstream f(g_srv_log_path, std::ios::binary);
        if (!f || !f.seekg(g_srv_log_off)) {
            why = "the file cannot be opened at its last read offset";
            break;
        }
        std::vector<std::string> res;
        std::streamoff off = g_srv_log_off;
        std::string line;
        while (std::getline(f, line)) {
            if (f.eof()) {
                break; // a line without its newline yet: read it again later
            }
            off += (std::streamoff) line.size() + 1;
            if (line.find(marker) != std::string::npos) {
                g_srv_log_off = off;
                return res;
            }
            res.push_back(line);
        }
        if (f.bad()) {
            why = "a read of the file failed";
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    printf("INVALID: the server messages in %s cannot be read to the marker (%s)%s\n", g_srv_log_path.c_str(), why,
            n_fail > 0 ? "; a check failed before, so the run is a FAIL" : "");
    fflush(stdout);
    std::exit(n_fail > 0 ? 1 : 2);
}

static const char * replay_refusal = "--sched-invariant: the speculative decoding of this configuration restores a checkpoint after a partial acceptance (";

// the counter lines "draft replays = R of P verify steps ..." in lines: false if there is none
static bool replay_counts(const std::vector<std::string> & lines, int & n_replay, int & n_partial, int & n_lines) {
    n_replay = n_partial = n_lines = 0;
    for (const auto & l : lines) {
        const size_t p = l.find("draft replays = ");
        int r = 0, q = 0;
        if (p != std::string::npos && sscanf(l.c_str() + p, "draft replays = %d of %d verify steps", &r, &q) == 2) {
            n_replay  += r;
            n_partial += q;
            n_lines++;
        }
    }
    return n_lines > 0;
}

// the g of "#calls(b,g,a)" in the statistics line of implementation name (common_speculative_print_stats, trace level); -1 when there is
// not exactly one such line
static long stat_calls_g(const std::vector<std::string> & lines, const std::string & name) {
    long g = -1;
    int  n = 0;
    for (const auto & l : lines) {
        const size_t p = l.find("statistics ");
        char nm[64] = {};
        long b = 0, gg = 0, a = 0;
        if (p != std::string::npos && sscanf(l.c_str() + p, "statistics %63[^:]: #calls(b,g,a) = %ld %ld %ld", nm, &b, &gg, &a) == 4) {
            std::string t = nm;
            t.erase(0, t.find_first_not_of(' '));
            if (t == name) {
                g = gg;
                n++;
            }
        }
    }
    return n == 1 ? g : -1;
}

// replay: the start refusal under --sched-invariant and the replay counter
static void run_replay(const common_params & params_in) {
    enum kind { PROD, NO_SNAPSHOTS, LONG_DRAFTS, MTP_ZERO, NGRAM_SHORT_M };
    auto make = [&](kind k, bool sched) {
        common_params params = base_params(params_in);
        params.n_parallel      = 1;
        params.sched_invariant = sched;
        if (k == NO_SNAPSHOTS) {
            // the target keeps n-max snapshots of draft-mtp (the model loads its MTP layer only with draft-mtp)
            params.speculative.types       = { COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
            params.speculative.draft.n_max = 0;
        } else if (k == LONG_DRAFTS || k == NGRAM_SHORT_M) {
            params.speculative.types = { COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        } else if (k == MTP_ZERO) {
            params.speculative.draft.n_max = 0;
        }
        // ngram-simple: the last token alone as the key, so a token seen before gives a draft of its next tokens
        params.speculative.ngram_simple.size_n   = 1;
        params.speculative.ngram_simple.size_m   = 5;
        params.speculative.ngram_simple.min_hits = 1;
        if (k == NGRAM_SHORT_M) {
            // an m-gram shorter than the n-gram: ngram-simple never drafts
            params.speculative.ngram_simple.size_n = 6;
        }
        return params;
    };
    const char * name[] = { "the production shape (draft-mtp, n-max 3)", "ngram-simple drafts of 5 before draft-mtp n-max 0 (no recurrent-state snapshots)",
                            "ngram-simple drafts of 5 before draft-mtp n-max 3 (3 snapshots)", "draft-mtp n-max 0 alone (no recurrent-state snapshots)",
                            "ngram-simple n-gram 6 / m-gram 5 before draft-mtp n-max 3 (3 snapshots)" };
    const char * why[]  = { "", "the target memory can only remove whole sequences", "drafts of up to 5 tokens, the target keeps 3 recurrent-state snapshots", "", "" };

    // a request of 40 tokens after a prompt of tokens that repeat: drafts, and the target rejects some of their tokens
    auto request = [](test_server & srv, test_server::result & res) {
        const int n_vocab = llama_vocab_n_tokens(srv.vocab);
        llama_tokens prompt;
        for (int r = 0; r < 4; ++r) {
            const llama_tokens part = make_tokens(16, 30 + r % 2, n_vocab);
            prompt.insert(prompt.end(), part.begin(), part.end());
        }
        auto rd = srv.post(0, prompt, { { "n_predict", 40 }, { "temperature", 0.0 }, { "cache_prompt", false }, { "ignore_eos", true } });
        res = test_server::wait(*rd);
        return res.ok;
    };
    auto counts = [](int n_replay, int n_partial, int n_lines) {
        return std::to_string(n_replay) + " replays of " + std::to_string(n_partial) + " verify steps with a partial acceptance (" + std::to_string(n_lines) + " line)";
    };

    // the statistics lines of the implementations are printed at trace level
    const int verbosity = common_log_get_verbosity_thold();
    common_log_set_verbosity_thold(LOG_LEVEL_TRACE);

    // Two slots need room for two sampled tokens plus six draft tokens in one logical call.
    for (const kind k : { PROD, NGRAM_SHORT_M }) {
        for (int n_batch : { 7, 8 }) {
            common_params params = make(k, true);
            params.n_parallel = 2;
            params.n_batch = n_batch;
            params.n_ubatch = 6;
            test_server srv;
            srv_log_lines();
            const bool started = srv.start(params);
            srv.stop();
            const auto lines = srv_log_lines();
            const bool named = std::any_of(lines.begin(), lines.end(), [](const auto & line) {
                return line.find("--sched-invariant: --batch-size") != std::string::npos;
            });
            check(n_batch == 8 ? started && !named : !started && named,
                    string_format("replay: two slots with %s, logical batch %d %s verification", name[k], n_batch, n_batch == 8 ? "fits" : "cannot hold"));
        }
    }

    for (const bool sched : { true, false }) {
        for (const kind k : { PROD, NO_SNAPSHOTS, LONG_DRAFTS, MTP_ZERO, NGRAM_SHORT_M }) {
            const std::string m = std::string("replay: ") + (sched ? "--sched-invariant, " : "without --sched-invariant, ") + name[k] + ": ";
            // each arm below has its request check also when the server did not start (then it fails)
            const bool want_request = (sched && (k == PROD || k == NGRAM_SHORT_M)) || (!sched && k == NO_SNAPSHOTS) || k == MTP_ZERO;

            test_server srv;
            srv_log_lines();
            const bool started = srv.start(make(k, sched));
            test_server::result res;
            const bool ok = started && want_request && request(srv, res);
            srv.stop();
            // the messages of the whole arm, after its server stopped
            const auto lines = srv_log_lines();
            int n_refusal = 0;
            bool named = false;
            for (const auto & l : lines) {
                if (l.find(replay_refusal) != std::string::npos) {
                    n_refusal++;
                    named = named || l.find(std::string(replay_refusal) + why[k] + ")") != std::string::npos;
                }
            }
            if (sched && (k == NO_SNAPSHOTS || k == LONG_DRAFTS)) {
                check(!started && n_refusal == 1 && named, m + "the start is refused with the named error (" + why[k] + ")");
                continue;
            }
            check(started && n_refusal == 0, m + "the server starts");
            if (!want_request) {
                continue;
            }
            int n_replay = 0, n_partial = 0, n_lines = 0;
            replay_counts(lines, n_replay, n_partial, n_lines);
            const long g_mtp   = stat_calls_g(lines, "draft-mtp");
            const long g_ngram = stat_calls_g(lines, "ngram-simple");
            auto g_str = [](const char * name, long g) {
                return std::string(name) + (g < 0 ? " statistics line MISSING" : " statistics line: g = " + std::to_string(g));
            };
            if (k == MTP_ZERO) {
                // n-max 0: no proposal at all, so no draft line and no verify step
                check(ok && res.stats.n_gen == 40 && res.stats.n_draft_tokens == 0 && res.stats.n_draft_verif_steps == 0 && n_lines == 0,
                        m + "no draft: " + std::to_string(res.stats.n_draft_tokens) + " draft tokens and " + std::to_string(res.stats.n_draft_verif_steps) +
                        " verify steps in " + std::to_string(res.stats.n_gen) + " generated tokens, " + counts(n_replay, n_partial, n_lines));
                check(ok && g_mtp == 0, m + "draft-mtp is not asked for a draft (" + g_str("draft-mtp", g_mtp) + ")");
            } else if (sched) {
                check(ok && n_lines == 1 && n_partial > 0 && n_replay == 0, m + "the counter line of a request: " + counts(n_replay, n_partial, n_lines));
                if (k == PROD) {
                    check(ok && g_mtp > 0, m + "draft-mtp is asked for drafts (" + g_str("draft-mtp", g_mtp) + ")");
                } else {
                    check(ok && g_ngram == 0 && g_mtp > 0, m + "ngram-simple is not asked, draft-mtp after it is (" + g_str("ngram-simple", g_ngram) + ", " +
                            g_str("draft-mtp", g_mtp) + ")");
                }
            } else {
                check(ok && n_lines == 1 && n_partial > 0 && n_replay == n_partial, m + "the counter line of a request: " + counts(n_replay, n_partial, n_lines));
            }
        }
    }

    common_log_set_verbosity_thold(verbosity);
}

// the fields of the line "speculative settings: ..." in l; false if l is not such a line or a field does not parse
struct spec_settings {
    std::string types;
    int   n_max = -1, shortlist_n = -1, sched_invariant = -1, shortlist_kept = -1;
    float p_min = -1.0f;
};

static bool parse_spec_settings(const std::string & l, spec_settings & r) {
    const size_t p = l.find("speculative settings: ");
    if (p == std::string::npos) {
        return false;
    }
    char types[64] = {}, pmin[64] = {};
    if (sscanf(l.c_str() + p, "speculative settings: types = %63[^,], n_max = %d, p_min = %63[^,], shortlist_n = %d, sched_invariant = %d, shortlist_kept = %d",
               types, &r.n_max, pmin, &r.shortlist_n, &r.sched_invariant, &r.shortlist_kept) != 6) {
        return false;
    }
    char * end = nullptr;
    r.p_min = strtof(pmin, &end);
    r.types = types;
    return end != pmin && *end == '\0';
}

// witness: the line of the speculative settings, once after a successful first load, with the values of the start
static void run_witness(const common_params & params_in) {
    enum arm_kind { ON, OFF, REFUSED, LATE_FAIL, PMIN, CLI_ON, CLI_OFF, SAVE_CLI, SAVE_ENV };
    const char * name[] = { "--sched-invariant (set by hand)", "without --sched-invariant", "a start that the replay check refuses",
                            "a start that fails after the speculative checks (a chat template that does not parse)", "p_min 0.0004",
                            "--sched-invariant on the command line", "--no-sched-invariant on the command line",
                            "--slot-save-path on the command line", "LLAMA_ARG_SLOT_SAVE_PATH in the environment" };
    const char * tmp = getenv("TMPDIR");
    const std::string save_dir = std::string(tmp && tmp[0] ? tmp : "/tmp");
    for (const arm_kind arm : { ON, OFF, REFUSED, LATE_FAIL, PMIN, CLI_ON, CLI_OFF, SAVE_CLI, SAVE_ENV }) {
        common_params params = base_params(params_in);
        params.n_parallel                       = 1;
        params.sched_invariant                  = arm != OFF;
        params.speculative.draft.shortlist_kept = arm != OFF; // as --sched-invariant sets it
        bool parsed = true;
        if (arm == REFUSED) {
            // drafts of 5, 3 snapshots
            params.speculative.types = { COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
            params.speculative.ngram_simple.size_n = 1;
            params.speculative.ngram_simple.size_m = 5;
        } else if (arm == LATE_FAIL) {
            params.use_jinja     = true;
            params.chat_template = "{% if %}";
        } else if (arm == PMIN) {
            params.speculative.draft.p_min = 0.0004f;
        } else if (arm == SAVE_CLI || arm == SAVE_ENV) {
            // the directory as the argument parser sets it (it adds the separator at the end)
            common_params cli;
            std::string a0 = "test-server-sched", a1 = "-m", a2 = params_in.model.path, a3 = "--slot-save-path", a4 = save_dir;
            char * argv_save[] = { a0.data(), a1.data(), a2.data(), a3.data(), a4.data() };
            if (arm == SAVE_ENV) {
                setenv("LLAMA_ARG_SLOT_SAVE_PATH", save_dir.c_str(), 1);
            }
            parsed = common_params_parse(arm == SAVE_CLI ? 5 : 3, argv_save, cli, LLAMA_EXAMPLE_SERVER);
            if (arm == SAVE_ENV) {
                unsetenv("LLAMA_ARG_SLOT_SAVE_PATH");
            }
            params.slot_save_path = cli.slot_save_path;
        } else if (arm == CLI_ON || arm == CLI_OFF) {
            // the two fields as the argument parser sets them (the command line wins over LLAMA_ARG_SCHED_INVARIANT)
            common_params cli;
            std::string a0 = "test-server-sched", a1 = "-m", a2 = params_in.model.path, a3 = arm == CLI_ON ? "--sched-invariant" : "--no-sched-invariant";
            char * argv_cli[] = { a0.data(), a1.data(), a2.data(), a3.data() };
            parsed = common_params_parse(4, argv_cli, cli, LLAMA_EXAMPLE_SERVER);
            params.sched_invariant                  = cli.sched_invariant;
            params.speculative.draft.shortlist_kept = cli.speculative.draft.shortlist_kept;
        }
        const int want_on = arm == OFF || arm == CLI_OFF ? 0 : 1;

        test_server srv;
        srv_log_lines();
        const bool started = parsed && srv.start(params);
        srv.stop();
        int n_line = 0, n_bad = 0, n_save = 0;
        std::string save_text;
        spec_settings got;
        for (const auto & l : srv_log_lines()) {
            if (l.find("speculative settings: ") != std::string::npos) {
                n_line++;
                n_bad += !parse_spec_settings(l, got);
            }
            const size_t ps = l.find("slot save path: ");
            if (ps != std::string::npos) {
                n_save++;
                save_text = l.substr(ps);
            }
        }
        const std::string m = std::string("witness: ") + name[arm] + ": ";
        if (arm == REFUSED || arm == LATE_FAIL) {
            check(!started && n_line == 0 && n_save == 0, m + "the start fails and prints no line of the speculative settings and no slot save path line (" +
                    std::to_string(n_line) + " / " + std::to_string(n_save) + " lines)");
        } else if (arm == SAVE_CLI || arm == SAVE_ENV) {
            const std::string want = "slot save path: \"" + save_dir + (save_dir.back() == '/' ? "" : "/") + "\" (slot save / restore on)";
            check(parsed && started && n_save == 1 && save_text == want, m + "one line \"" + want + "\" (" + std::to_string(n_save) + " lines: \"" + save_text + "\")");
        } else {
            const bool same = got.types == "draft-mtp" && got.n_max == 3 && got.p_min == params.speculative.draft.p_min && got.shortlist_n == 0 &&
                              got.sched_invariant == want_on && got.shortlist_kept == want_on;
            check(parsed && started && n_line == 1 && n_bad == 0 && same && n_save == 1 && save_text == "slot save path: empty (slot save / restore off)",
                    m + "one line, its fields are the values of the start, and \"slot save path: empty\" (" + std::to_string(n_save) + " slot save path lines; " + std::to_string(n_line) +
                    " lines, " + std::to_string(n_bad) + " not parsed; types = " + got.types + ", n_max = " + std::to_string(got.n_max) +
                    ", p_min = " + string_format("%.9g", (double) got.p_min) + " for " + string_format("%.9g", (double) params.speculative.draft.p_min) +
                    ", sched_invariant = " + std::to_string(got.sched_invariant) + ", shortlist_kept = " + std::to_string(got.shortlist_kept) +
                    " for " + std::to_string(want_on) + ")");
        }
    }
}

// the values of a line "busy wall <when>: A s with >= 1 active slot, G s with >= 2 generating slots, D s in decode calls of the target" (the
// whole rest of the line); false for another form
static bool parse_busy(const std::string & l, const std::string & when, double & active, double & gen2, double & decode) {
    const std::string head = "busy wall " + when + ": ";
    const size_t p = l.find(head);
    if (p == std::string::npos) {
        return false;
    }
    const char * rest = l.c_str() + p + head.size();
    int n = -1;
    if (sscanf(rest, "%lf s with >= 1 active slot, %lf s with >= 2 generating slots, %lf s in decode calls of the target%n", &active, &gen2, &decode, &n) != 3) {
        return false;
    }
    return n >= 0 && rest[n] == '\0' && string_format("%.3f s with >= 1 active slot, %.3f s with >= 2 generating slots, %.3f s in decode calls of the target",
            active, gen2, decode) == rest;
}

// the metrics of the server context through a metrics task, and their /metrics text
static bool read_metrics(test_server & srv, server_metrics & m, std::string & text) {
    std::unique_ptr<server_response_reader> rd(new server_response_reader(srv.ctx.get_response_reader()));
    server_task task(SERVER_TASK_TYPE_METRICS);
    task.id = rd->get_new_id();
    rd->post_task(std::move(task), true);
    auto out = rd->next([]() { return false; });
    auto * res = out ? dynamic_cast<server_task_result_metrics *>(out.get()) : nullptr;
    if (res == nullptr) {
        return false;
    }
    m    = res->metrics;
    text = res->to_metrics();
    return true;
}

// busy: the busy-wall counters (U32) of a server context with two slots, see the header
static void run_busy(const common_params & params_in) {
    srv_log_lines(); // the messages before this case are not looked at
    server_metrics m1;
    server_metrics m2;
    bool have_m2 = false;
    {
        test_server srv;
        if (!srv.start(base_params(params_in))) {
            check(false, "busy: the server context loads the model");
            return;
        }
        const int n_vocab = llama_vocab_n_tokens(srv.vocab);
        std::string text;

        const json data_a = { { "n_predict", 20 }, { "temperature", 0.0 }, { "cache_prompt", false }, { "ignore_eos", true } };
        const auto ra = test_server::wait(*srv.post(0, make_tokens(24, 7, n_vocab), data_a));
        check(ra.ok, "busy: A alone ends without an error" + (ra.ok ? std::string() : ": " + ra.err));
        const bool have_m1 = read_metrics(srv, m1, text);
        check(have_m1 && m1.t_busy_active_us > 0, "busy: A alone: the steps with >= 1 active slot took > 0 s (" + std::to_string(m1.t_busy_active_us) + " us)");
        check(have_m1 && m1.t_busy_gen2_us == 0, "busy: A alone: no step began with >= 2 generating slots (" + std::to_string(m1.t_busy_gen2_us) + " us)");
        check(have_m1 && m1.t_busy_decode_us > 0, "busy: A alone: the decode calls of the target took > 0 s (" + std::to_string(m1.t_busy_decode_us) + " us)");

        const json data_ab = { { "n_predict", 60 }, { "temperature", 0.0 }, { "cache_prompt", false }, { "ignore_eos", true } };
        auto rda = srv.post(0, make_tokens(24, 8, n_vocab), data_ab);
        auto rdb = srv.post(1, make_tokens(24, 9, n_vocab), data_ab);
        const auto rA = test_server::wait(*rda);
        const auto rB = test_server::wait(*rdb);
        check(rA.ok && rB.ok, "busy: A and B end without an error" + (rA.ok && rB.ok ? std::string() : ": " + rA.err + " / " + rB.err));
        have_m2 = read_metrics(srv, m2, text);
        check(have_m2 && m2.t_busy_gen2_us > 0, "busy: A and B: the steps with >= 2 generating slots took > 0 s (" + std::to_string(m2.t_busy_gen2_us) + " us)");
        check(have_m1 && have_m2 && m2.t_busy_active_us >= m1.t_busy_active_us && m2.t_busy_gen2_us >= m1.t_busy_gen2_us &&
                m2.t_busy_decode_us >= m1.t_busy_decode_us,
                "busy: A and B: no counter went down (" + std::to_string(m2.t_busy_active_us) + " / " + std::to_string(m2.t_busy_gen2_us) + " / " +
                std::to_string(m2.t_busy_decode_us) + " us)");
        int n_ok = 0;
        for (const auto & [name, us] : std::vector<std::pair<std::string, uint64_t>> {
                { "busy_active_seconds_total", m2.t_busy_active_us }, { "busy_generating2_seconds_total", m2.t_busy_gen2_us },
                { "busy_decode_seconds_total", m2.t_busy_decode_us } }) {
            std::stringstream want;
            want << "\nllamacpp:" << name << " " << us / 1.e6 << "\n";
            n_ok += text.find(want.str()) != std::string::npos && text.find("# TYPE llamacpp:" + name + " counter\n") != std::string::npos;
        }
        check(have_m2 && n_ok == 3, "busy: the /metrics text has the three busy-wall counters with the values of the metrics task (" + std::to_string(n_ok) + " of 3)");

        srv.stop();
    }

    // the server context is gone: its "at the end" line is written
    const auto lines = srv_log_lines();
    std::vector<std::array<double, 3>> so_far;
    std::vector<std::array<double, 3>> at_end;
    int n_so_far = 0;
    int n_at_end = 0;
    for (const auto & l : lines) {
        std::array<double, 3> v = { -1, -1, -1 };
        if (l.find("busy wall so far:") != std::string::npos) {
            n_so_far++;
            if (parse_busy(l, "so far", v[0], v[1], v[2])) {
                so_far.push_back(v);
            }
        }
        if (l.find("busy wall at the end:") != std::string::npos) {
            n_at_end++;
            if (parse_busy(l, "at the end", v[0], v[1], v[2])) {
                at_end.push_back(v);
            }
        }
    }
    check(n_so_far == 3 && so_far.size() == 3, "busy: one line \"busy wall so far: ...\" of the exact form per request that generated tokens (" +
            std::to_string(n_so_far) + " lines, " + std::to_string(so_far.size()) + " of the form, want 3)");
    bool up = so_far.size() == 3 && so_far[0][1] == 0.0;
    for (size_t i = 1; i < so_far.size(); i++) {
        for (int k = 0; k < 3; k++) {
            up = up && so_far[i][k] >= so_far[i - 1][k];
        }
    }
    check(up, "busy: the 3 \"so far\" lines do not go down, the first (A alone) has 0.000 s with >= 2 generating slots");
    bool end_ok = n_at_end == 1 && at_end.size() == 1 && have_m2;
    if (end_ok) {
        const uint64_t us[3] = { m2.t_busy_active_us, m2.t_busy_gen2_us, m2.t_busy_decode_us };
        for (int k = 0; k < 3; k++) {
            end_ok = end_ok && at_end[0][k] >= atof(string_format("%.3f", us[k] / 1e6).c_str());
        }
        end_ok = end_ok && at_end[0][1] > 0.0 && at_end[0][1] <= at_end[0][0] && at_end[0][2] <= at_end[0][0];
    }
    check(end_ok, "busy: one line \"busy wall at the end: ...\" of the exact form when the server context goes away: not below the last metrics read, > 0 s "
            "with >= 2 generating slots, >= 2 generating and decode not more than >= 1 active (" + std::to_string(n_at_end) + " lines)");
}

// fail-exc / fail-exc-off: an exception out of a target decode call. The eval callback of both contexts throws once, in the first graph
// after the rows of g_exc_seq at g_exc_pos or later are in the memory of the target and not in the draft (so in a target ubatch of it);
// fail-exc-mirror (g_exc_mirror): in the first graph after they are in the draft memory and the draft does not end past the target (an
// ubatch of the MTP mirror, not a draft step)
static std::atomic<bool> g_exc_armed(false);
static bool              g_exc_mirror = false;
static std::atomic<int>  g_exc_fired(0);
static llama_context *   g_exc_tgt = nullptr;
static llama_context *   g_exc_dft = nullptr;
static int               g_exc_seq = 1;
static llama_pos         g_exc_pos = 0;
static size_t            g_exc_rec = 0; // the records logged when it fired

static bool exc_eval_cb(struct ggml_tensor * /*t*/, bool ask, void * /*user_data*/) {
    if (!ask || !g_exc_armed || g_exc_tgt == nullptr) {
        return false;
    }
    const llama_pos p_tgt = llama_memory_seq_pos_max(llama_get_memory(g_exc_tgt), g_exc_seq);
    const llama_pos p_dft = g_exc_dft ? llama_memory_seq_pos_max(llama_get_memory(g_exc_dft), g_exc_seq) : -1;
    if (g_exc_mirror ? (p_dft < g_exc_pos || p_dft > p_tgt) : (p_tgt < g_exc_pos || p_dft >= g_exc_pos)) {
        return false;
    }
    g_exc_armed = false;
    {
        std::lock_guard<std::mutex> lock(g_log_mutex);
        g_exc_rec = g_ubatches.size();
    }
    g_exc_fired++;
    throw std::runtime_error(g_exc_mirror ? "test eval callback: an exception in a mirror ubatch" : "test eval callback: an exception in a target ubatch");
}

static void run_fail_exc(const common_params & params_in, bool sched_inv, bool mirror = false) {
    const std::string name = !sched_inv ? "fail-exc-off" : mirror ? "fail-exc-mirror" : "fail-exc";
    const char * other = getenv("LLAMA_TEST_SCHED_OTHER_MODEL");
    if (other == nullptr) {
        check(false, name + ": LLAMA_TEST_SCHED_OTHER_MODEL is set (the qwen35moe MTP model of this case)");
        return;
    }
    common_params params = base_params(params_in);
    params.model.path      = other;
    params.sched_invariant = sched_inv;
    params.n_parallel      = 3;
    params.n_ctx           = 512;

    auto data_n = [](int n, bool stream, bool cache) {
        return json { { "n_predict", n }, { "temperature", 0.0 }, { "cache_prompt", cache }, { "ignore_eos", true }, { "stream", stream },
            { "return_tokens", true } };
    };
    const int n_gen = 48;
    llama_tokens pa, pb, pc;
    llama_tokens tok_a, tok_b, tok_c;

    // each request alone, in a server of its own (no eval callback)
    auto alone = [&](int slot, const llama_tokens & prompt, int n, llama_tokens & tokens) {
        test_server srv;
        if (!srv.start(params)) {
            return false;
        }
        auto rd = srv.post(slot, prompt, data_n(n, false, false));
        const auto r = test_server::wait(*rd);
        tokens = r.tokens;
        srv.stop();
        return r.ok && (int) tokens.size() == n;
    };
    {
        llama_model_params mparams = llama_model_default_params();
        mparams.vocab_only = true;
        llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mparams);
        if (model == nullptr) {
            check(false, name + ": the vocabulary of the model loads");
            return;
        }
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        llama_model_free(model);
        pa = make_tokens(20, 41, n_vocab);
        pb = make_tokens(20, 42, n_vocab);
        pc = make_tokens(200, 43, n_vocab);
    }
    check(alone(0, pa, n_gen, tok_a) && alone(1, pb, n_gen, tok_b) && (!sched_inv || alone(2, pc, 16, tok_c)), name + ": the requests alone");

    common_params pe = params;
    pe.cb_eval           = exc_eval_cb;
    pe.cb_eval_user_data = nullptr;
    g_exc_armed  = false;
    g_exc_fired  = 0;
    g_exc_mirror = mirror;
    test_server srv;
    if (!srv.start(pe, [](server_context & ctx) {
            g_exc_tgt = ctx.get_llama_context();
            g_exc_dft = ctx.get_llama_context_dft();
        })) {
        check(false, name + ": the server context loads the model");
        return;
    }
    take_records();
    auto rda = srv.post(0, pa, data_n(n_gen, true, false));
    auto rdb = srv.post(1, pb, data_n(n_gen, true, false));
    llama_tokens got_a, got_b;
    const bool started = test_server::read_tokens(*rda, 1, got_a) && test_server::read_tokens(*rdb, 4, got_b);
    check(started, name + ": A and B generate");
    // a few steps later, while C prompts
    g_exc_seq = 1;
    g_exc_pos = (llama_pos) pb.size() + 12;
    std::unique_ptr<server_response_reader> rdc;
    if (sched_inv) {
        rdc = srv.post(2, pc, data_n(16, false, false));
    }
    g_exc_armed = true;

    const auto ra = test_server::wait(*rda);
    const auto rb = test_server::wait(*rdb);
    test_server::result rc;
    if (rdc) {
        rc = test_server::wait(*rdc);
    }
    got_a.insert(got_a.end(), ra.tokens.begin(), ra.tokens.end());
    got_b.insert(got_b.end(), rb.tokens.begin(), rb.tokens.end());
    const auto recs = take_records();
    printf("%s: fired %d, A %s (%zu tokens), B %s (%zu tokens), C %s\n", name.c_str(), g_exc_fired.load(), ra.ok ? "ok" : ra.err.c_str(), got_a.size(),
            rb.ok ? "ok" : rb.err.c_str(), got_b.size(), rdc ? (rc.ok ? "ok" : rc.err.c_str()) : "not sent");
    check(g_exc_fired == 1 && !g_exc_armed, name + ": the eval callback threw once");

    // the failed call: the last input batch logged before the throw; it holds generated rows of A and B only
    int i_call = -1;
    for (size_t i = 0; i < recs.size() && i < g_exc_rec; i++) {
        if (recs[i].input) {
            i_call = (int) i;
        }
    }
    bool call_ok = i_call >= 0 && recs[i_call].draft == mirror;
    for (size_t k = 0; call_ok && k < recs[i_call].rows.size(); k++) {
        const auto & r = recs[i_call].rows[k];
        call_ok = (r.seq == 0 || r.seq == 1) && r.pos >= (llama_pos) pa.size();
    }
    check(call_ok, name + (mirror ? ": the failed call was the mirror call of generated rows of A and B only" :
                ": the failed call was a target call of generated rows of A and B only"));

    const std::string err = mirror ? "failed to process speculative batch" : "decode() failed: test eval callback: an exception in a target ubatch";
    check(!ra.ok && ra.err == err && !rb.ok && rb.err == err, name + ": A and B end with \"" + err + "\" (A: " + (ra.ok ? "ok" : ra.err) + ", B: " +
            (rb.ok ? "ok" : rb.err) + ")");
    auto is_prefix = [](const llama_tokens & got, const llama_tokens & all) {
        return !got.empty() && got.size() < all.size() && std::equal(got.begin(), got.end(), all.begin());
    };
    check(is_prefix(got_a, tok_a) && is_prefix(got_b, tok_b),
            string_format("%s: A and B got the first %zu / %zu tokens of their requests alone, none twice", name.c_str(), got_a.size(), got_b.size()));
    if (sched_inv) {
        bool c_after = false;
        for (size_t j = i_call + 1; i_call >= 0 && j < recs.size(); j++) {
            for (const auto & r : recs[j].rows) {
                c_after = c_after || (recs[j].input && !recs[j].draft && r.seq == 2 && r.pos < (llama_pos) pc.size());
            }
        }
        check(c_after, name + ": C prompted after the failed call");
        check(rc.ok && rc.tokens == tok_c, name + ": C, not in the failed call, completes with the tokens of C alone (" + (rc.ok ? "ok" : rc.err) + ")");
    }

    // the next request of B, then of A, on its slot with the prompt cache on: no token of the failed state is reused
    for (int k = 0; k < 2; k++) {
        const int slot = k == 0 ? 1 : 0;
        auto rd = srv.post(slot, k == 0 ? pb : pa, data_n(n_gen, false, true));
        const auto r = test_server::wait(*rd);
        check(r.ok && r.n_cache == 0 && r.tokens == (k == 0 ? tok_b : tok_a),
                string_format("%s: the next request of %s on its slot reuses no token (%d cached) and gives the tokens of %s alone (%s)", name.c_str(),
                    k == 0 ? "B" : "A", r.n_cache, k == 0 ? "B" : "A", r.ok ? "ok" : r.err.c_str()));
    }

    auto rd = srv.post(2, make_tokens(30, 44, llama_vocab_n_tokens(srv.vocab)), data_prompt);
    check(test_server::wait(*rd).ok, name + ": the server completes the next request");

    srv.stop();
    g_exc_tgt    = nullptr;
    g_exc_dft    = nullptr;
    g_exc_mirror = false;
}

// fail-draft-exc: the eval callback throws in the first graph of the draft context where a row of g_exc_seq is 2 positions past the
// target rows of it (draft step 1 or later) and the target holds it at g_exc_pos or later, while seq 2 is in its prompt (the target holds
// a row of it and fewer than g_dexc_n2 rows: it prompts, so it does not draft)
static std::atomic<bool> g_dexc_armed(false);
static llama_pos         g_dexc_n2 = 0;

static bool dexc_eval_cb(struct ggml_tensor * /*t*/, bool ask, void * /*user_data*/) {
    if (!ask || !g_dexc_armed || g_exc_tgt == nullptr || g_exc_dft == nullptr) {
        return false;
    }
    const llama_pos p_tgt = llama_memory_seq_pos_max(llama_get_memory(g_exc_tgt), g_exc_seq);
    const llama_pos p_dft = llama_memory_seq_pos_max(llama_get_memory(g_exc_dft), g_exc_seq);
    const llama_pos p_c   = llama_memory_seq_pos_max(llama_get_memory(g_exc_tgt), 2);
    if (p_tgt < g_exc_pos || p_dft < p_tgt + 2 || p_c < 0 || p_c >= g_dexc_n2 - 1) {
        return false;
    }
    g_dexc_armed = false;
    g_exc_fired++;
    throw std::runtime_error("test eval callback: an exception in a draft ubatch");
}

static void run_fail_draft_exc(const common_params & params_in) {
    const std::string name = "fail-draft-exc";
    const char * other = getenv("LLAMA_TEST_SCHED_OTHER_MODEL");
    if (other == nullptr) {
        check(false, name + ": LLAMA_TEST_SCHED_OTHER_MODEL is set (the qwen35moe MTP model of this case)");
        return;
    }
    common_params params = base_params(params_in);
    params.model.path      = other;
    params.sched_invariant = true;
    params.n_parallel      = 3;
    params.n_ctx           = 512;

    auto data_n = [](int n, bool stream, bool cache) {
        return json { { "n_predict", n }, { "temperature", 0.0 }, { "cache_prompt", cache }, { "ignore_eos", true }, { "stream", stream },
            { "return_tokens", true } };
    };
    const int n_gen = 48;
    llama_tokens pa, pb, pc, pd;
    llama_tokens tok_a, tok_b, tok_c, tok_d;

    auto alone = [&](int slot, const llama_tokens & prompt, int n, llama_tokens & tokens) {
        test_server srv;
        if (!srv.start(params)) {
            return false;
        }
        auto rd = srv.post(slot, prompt, data_n(n, false, false));
        const auto r = test_server::wait(*rd);
        tokens = r.tokens;
        srv.stop();
        return r.ok && (int) tokens.size() == n;
    };
    {
        llama_model_params mparams = llama_model_default_params();
        mparams.vocab_only = true;
        llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mparams);
        if (model == nullptr) {
            check(false, name + ": the vocabulary of the model loads");
            return;
        }
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        llama_model_free(model);
        pa = make_tokens(20, 51, n_vocab);
        pb = make_tokens(20, 52, n_vocab);
        pc = make_tokens(200, 53, n_vocab);
        pd = make_tokens(20, 54, n_vocab);
    }
    check(alone(0, pa, n_gen, tok_a) && alone(1, pb, n_gen, tok_b) && alone(2, pc, 16, tok_c) && alone(2, pd, 24, tok_d), name + ": the requests alone");

    common_params pe = params;
    pe.cb_eval           = dexc_eval_cb;
    pe.cb_eval_user_data = nullptr;
    g_dexc_armed = false;
    g_exc_fired  = 0;
    test_server srv;
    if (!srv.start(pe, [](server_context & ctx) {
            g_exc_tgt = ctx.get_llama_context();
            g_exc_dft = ctx.get_llama_context_dft();
        })) {
        check(false, name + ": the server context loads the model");
        return;
    }
    check(g_exc_dft != nullptr, name + ": the server has a draft context");
    auto rda = srv.post(0, pa, data_n(n_gen, true, false));
    auto rdb = srv.post(1, pb, data_n(n_gen, true, false));
    llama_tokens got_a, got_b;
    const bool started = test_server::read_tokens(*rda, 1, got_a) && test_server::read_tokens(*rdb, 4, got_b);
    check(started, name + ": A and B generate");
    // the first draft step 1 of B once C has prompt rows in the memory and has not finished its prompt
    g_exc_seq    = 1;
    g_exc_pos    = (llama_pos) pb.size();
    g_dexc_n2    = (llama_pos) pc.size();
    g_dexc_armed = true;
    auto rdc = srv.post(2, pc, data_n(16, false, false));

    const auto ra = test_server::wait(*rda);
    const auto rb = test_server::wait(*rdb);
    const auto rc = test_server::wait(*rdc);
    got_a.insert(got_a.end(), ra.tokens.begin(), ra.tokens.end());
    got_b.insert(got_b.end(), rb.tokens.begin(), rb.tokens.end());
    printf("%s: fired %d, A %s (%zu tokens), B %s (%zu tokens), C %s\n", name.c_str(), g_exc_fired.load(), ra.ok ? "ok" : ra.err.c_str(), got_a.size(),
            rb.ok ? "ok" : rb.err.c_str(), got_b.size(), rc.ok ? "ok" : rc.err.c_str());
    check(g_exc_fired == 1 && !g_dexc_armed, name + ": the eval callback threw once");
    check(!ra.ok && ra.err == "failed to draft" && !rb.ok && rb.err == "failed to draft",
            name + ": A and B, the owners of the draft call, end with \"failed to draft\" (A: " + (ra.ok ? "ok" : ra.err) + ", B: " + (rb.ok ? "ok" : rb.err) + ")");
    auto is_prefix = [](const llama_tokens & got, const llama_tokens & all) {
        return !got.empty() && got.size() < all.size() && std::equal(got.begin(), got.end(), all.begin());
    };
    check(is_prefix(got_a, tok_a) && is_prefix(got_b, tok_b),
            string_format("%s: A and B got the first %zu / %zu tokens of their requests alone, none twice", name.c_str(), got_a.size(), got_b.size()));
    check(rc.ok && rc.tokens == tok_c, name + ": C completes with the tokens of C alone (" + (rc.ok ? "ok" : rc.err) + ")");

    // D drafts in the slot of C: a draft call drafts D only
    auto rdd = srv.post(2, pd, data_n(24, false, false));
    const auto rd_ = test_server::wait(*rdd);
    check(rd_.ok && rd_.tokens == tok_d && rd_.n_draft > 0, string_format("%s: D completes with the tokens of D alone and drafts (%s, %lld drafted)", name.c_str(),
                rd_.ok ? "ok" : rd_.err.c_str(), (long long) rd_.n_draft));

    // the next request of A and of B on its slot: the tokens of the request alone
    for (int k = 0; k < 2; k++) {
        const int slot = k == 0 ? 0 : 1;
        auto rd = srv.post(slot, k == 0 ? pa : pb, data_n(n_gen, false, true));
        const auto r = test_server::wait(*rd);
        check(r.ok && r.n_cache == 0 && r.tokens == (k == 0 ? tok_a : tok_b),
                string_format("%s: the next request of %s on its slot reuses no token (%d cached) and gives the tokens of %s alone (%s)", name.c_str(),
                    k == 0 ? "A" : "B", r.n_cache, k == 0 ? "A" : "B", r.ok ? "ok" : r.err.c_str()));
    }

    srv.stop();
    g_exc_tgt = nullptr;
    g_exc_dft = nullptr;
}

// abort-off: the abort of a target decode call without --sched-invariant
static void run_abort_off(const common_params & params_in) {
    const std::string name = "abort-off";
    common_params params = base_params(params_in);
    params.sched_invariant = false;

    auto data_n = [](int n, bool stream, bool cache) {
        return json { { "n_predict", n }, { "temperature", 0.0 }, { "cache_prompt", cache }, { "ignore_eos", true }, { "stream", stream },
            { "return_tokens", true } };
    };
    llama_tokens pa, pb, tok_a, tok_b;
    {
        llama_model_params mparams = llama_model_default_params();
        mparams.vocab_only = true;
        llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mparams);
        if (model == nullptr) {
            check(false, name + ": the vocabulary of the model loads");
            return;
        }
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        llama_model_free(model);
        pa = make_tokens(20, 61, n_vocab);
        pb = make_tokens(70, 62, n_vocab);
    }
    auto alone = [&](int slot, const llama_tokens & prompt, int n, llama_tokens & tokens) {
        test_server srv;
        if (!srv.start(params)) {
            return false;
        }
        auto rd = srv.post(slot, prompt, data_n(n, false, false));
        const auto r = test_server::wait(*rd);
        tokens = r.tokens;
        srv.stop();
        return r.ok && (int) tokens.size() == n;
    };
    check(alone(0, pa, 16, tok_a) && alone(1, pb, 8, tok_b), name + ": the requests alone");

    // the abort of fail-ub: the first target ubatch after the rows of B (slot 1) at position 20 or later are in the memory, so B prompts
    // and A generates when it fires
    g_ub_armed = false;
    g_ub_fired = 0;
    test_server srv;
    if (!srv.start(params, [](server_context & ctx) {
            g_ub_ctx = ctx.get_llama_context();
            llama_set_abort_callback(g_ub_ctx, abort_ub, nullptr);
        })) {
        check(false, name + ": the server context loads the model");
        return;
    }
    auto rda = srv.post(0, pa, data_n(64, true, false));
    llama_tokens got_a;
    check(test_server::read_tokens(*rda, 1, got_a), name + ": A generates");
    g_ub_pos   = 20;
    g_ub_armed = true;
    auto rdb = srv.post(1, pb, data_n(8, false, false));

    const auto ra = test_server::wait(*rda);
    const auto rb = test_server::wait(*rdb);
    printf("%s: A %s, B %s, fired %d\n", name.c_str(), ra.ok ? "ok" : ra.err.c_str(), rb.ok ? "ok" : rb.err.c_str(), g_ub_fired.load());
    check(g_ub_fired == 1 && !g_ub_armed, name + ": one target ubatch was aborted");
    check(!ra.ok && ra.err == "Decode aborted." && !rb.ok && rb.err == "Decode aborted.",
            name + ": A and B end with \"Decode aborted.\" (A: " + (ra.ok ? "ok" : ra.err) + ", B: " + (rb.ok ? "ok" : rb.err) + ")");

    // the next request of B, then of A, on its slot with the prompt cache on
    for (int k = 0; k < 2; k++) {
        auto rd = srv.post(k == 0 ? 1 : 0, k == 0 ? pb : pa, data_n(k == 0 ? 8 : 16, false, true));
        const auto r = test_server::wait(*rd);
        check(r.ok && r.n_cache == 0 && r.tokens == (k == 0 ? tok_b : tok_a),
                string_format("%s: the next request of %s on its slot reuses no token (%d cached) and gives the tokens of %s alone (%s)", name.c_str(),
                    k == 0 ? "B" : "A", r.n_cache, k == 0 ? "B" : "A", r.ok ? "ok" : r.err.c_str()));
    }
    srv.stop();
    g_ub_ctx = nullptr;
}

// group-full: a full KV cache in a generated call whose first slot is a member of an n_cmpl group
static void run_group_full(const common_params & params_in) {
    const std::string name = "group-full";
    common_params params = base_params(params_in);
    params.sched_invariant     = true;
    params.n_parallel          = 3;
    params.speculative.types   = { COMMON_SPECULATIVE_TYPE_NONE };
    params.load_mtp            = true; // the model file has MTP layers, they are loaded and not used
    params.ctx_exceed_fail_one = true;
    params.kv_unified          = true;

    const int n_u = 60;
    auto data_u = json { { "n_predict", n_u }, { "temperature", 0.0 }, { "cache_prompt", false }, { "ignore_eos", true }, { "stream", false },
        { "return_tokens", true } };
    llama_tokens pp, pu, tok_u;
    {
        test_server srv;
        if (!srv.start(params)) {
            check(false, name + ": the server context loads the model (U alone)");
            return;
        }
        const int n_vocab = llama_vocab_n_tokens(srv.vocab);
        pp = make_tokens(100, 71, n_vocab);
        pu = make_tokens(50, 72, n_vocab);
        auto rd = srv.post(2, pu, data_u);
        const auto r = test_server::wait(*rd);
        tok_u = r.tokens;
        check(r.ok && (int) tok_u.size() == n_u, name + ": U alone");
        srv.stop();
    }

    test_server srv;
    if (!srv.start(params)) {
        check(false, name + ": the server context loads the model");
        return;
    }
    // streamed: read_members() waits for at most 2 s without a result
    json data_p = { { "n_predict", 200 }, { "temperature", 0.0 }, { "cache_prompt", false }, { "ignore_eos", true }, { "stream", true }, { "n_cmpl", 2 } };
    auto rds = srv.post_together({ { 0, pp, data_p }, { 2, pu, data_u } });
    std::vector<int> ids(rds.front()->id_tasks.begin(), rds.front()->id_tasks.end());
    std::sort(ids.begin(), ids.end());
    const auto rp = test_server::read_members(*rds.front(), ids);
    const auto ru = test_server::wait(*rds.back());
    bool p_ok = rp.size() == 2;
    for (const auto & m : rp) {
        p_ok = p_ok && m.n_err == 1 && m.n_final == 0 && m.err == "Context size has been exceeded.";
        printf("%s: task %d of P: %d errors (%s), %d final\n", name.c_str(), m.id_task, m.n_err, m.err.c_str(), m.n_final);
    }
    printf("%s: U %s, %zu tokens\n", name.c_str(), ru.ok ? "ok" : ru.err.c_str(), ru.tokens.size());
    check(p_ok, name + ": P and its child each end with one error \"Context size has been exceeded.\"");
    check(ru.ok && ru.tokens == tok_u, name + ": U completes with the tokens of U alone (" + (ru.ok ? "ok" : ru.err) + ")");

    auto rd = srv.post(0, make_tokens(30, 73, llama_vocab_n_tokens(srv.vocab)), data_prompt);
    check(test_server::wait(*rd).ok, name + ": the server completes the next request");
    srv.stop();
}

// fail-draft-off: a failed draft decode call without --sched-invariant
static void run_fail_draft_off(const common_params & params_in) {
    const std::string name = "fail-draft-off";
    common_params params = base_params(params_in);
    params.sched_invariant = false;

    const char * flag = getenv("LLAMA_TEST_FLAG");
    if (flag == nullptr || strcmp(flag, "1") != 0) {
        check(false, name + ": LLAMA_TEST_FLAG=1 (the draft failure hook needs it)");
        return;
    }
    const json data = { { "n_predict", 24 }, { "temperature", 0.0 }, { "cache_prompt", true }, { "ignore_eos", true }, { "return_tokens", true } };

    llama_tokens pa, tok_a;
    {
        test_server srv;
        if (!srv.start(params)) {
            check(false, name + ": the server context loads the model (A alone)");
            return;
        }
        pa = make_tokens(16, 81, llama_vocab_n_tokens(srv.vocab));
        auto rd = srv.post(0, pa, data);
        const auto r = test_server::wait(*rd);
        tok_a = r.tokens;
        check(r.ok && tok_a.size() == 24 && r.n_draft > 0, name + ": A alone drafts");
        srv.stop();
    }

    // Repeat the second-step miss with real cache pressure, without the hook.
    const json one = { { "n_predict", 1 }, { "temperature", 0.0 }, { "cache_prompt", true } };
    const std::pair<int, const char *> cases[] = { { 0, "0:0" }, { 1, "1:0" }, { 1, nullptr } };
    for (const auto & [step, hook] : cases) {
        const bool fill = hook == nullptr;
        const std::string label = name + (fill ? ": shared KV full" : ": no room at step " + std::to_string(step));
        set_env("LLAMA_TEST_DRAFT_FULL", hook);
        test_server srv;
        const bool started = srv.start(params);
        unsetenv("LLAMA_TEST_DRAFT_FULL");
        if (!started) {
            check(false, label + ": the server context loads the model");
            return;
        }

        if (fill) {
            // After A's prompt only one cell remains. The second draft step needs another cell.
            const auto other = make_tokens(params.n_ctx - (int) pa.size() - 1, 52, llama_vocab_n_tokens(srv.vocab));
            auto idle = srv.post(1, other, one);
            check(test_server::wait(*idle).ok, label + ": fill the idle slot");
        }
        std::vector<std::string> lines;
        const bool before = take_common_log(lines);
        auto rd = srv.post(0, pa, data);
        const auto r = test_server::wait(*rd);
        if (!take_common_log(lines) || !before) {
            invalid(label + ": missing common log marker");
        } else {
            const auto draws = draw_wits(lines, 0);
            if (fill) {
                check(count_lines(lines, "draft decode call at step 1 returned 1") > 0 &&
                        count_lines(lines, "purging slot 1 ") == 1, label + ": a real draft miss, then eviction of the idle slot");
            }
            check(count_lines(lines, k_clog_hook) == (fill ? 0 : 1) && draws.size() > 1 &&
                    draws.front().draws == string_format("draws %d, proposal []", step),
                    label + ": the first call drops its proposal and the next call drafts again");
        }
        check(r.ok && r.tokens == tok_a && r.n_draft > 0, label + ": A resumes drafting and completes as in the control");

        llama_tokens next = pa;
        next.insert(next.end(), r.tokens.begin(), r.tokens.end());
        auto rd2 = srv.post(0, next, one);
        const auto r2 = test_server::wait(*rd2);
        check(r2.ok && r2.n_cache == (int) next.size() - 1, label + ": the next request reuses the decoded prefix");
        srv.stop();

        // n_cache alone does not check the draft context without --sched-invariant.
        for (auto * ctx : { srv.ctx.get_llama_context(), srv.ctx.get_llama_context_dft() }) {
            auto * mem = ctx ? llama_get_memory(ctx) : nullptr;
            auto * hybrid = dynamic_cast<llama_memory_hybrid *>(mem);
            auto * kv = hybrid ? hybrid->get_mem_attn() : dynamic_cast<llama_kv_cache *>(mem);
            check(kv && kv->get_cells(0).seq_n_cells(0) == next.size() &&
                    llama_memory_seq_ends_at(mem, 0, (llama_pos) next.size() - 1),
                    label + (ctx == srv.ctx.get_llama_context() ? ": target" : ": draft") + " has exactly the extended prompt");
        }
    }

    setenv("LLAMA_TEST_DRAFT_FAIL", "1:0", 1);
    test_server srv;
    const bool started = srv.start(params);
    unsetenv("LLAMA_TEST_DRAFT_FAIL");
    if (!started) {
        check(false, name + ": the server context loads the model");
        return;
    }
    std::vector<std::string> lines;
    auto rd = srv.post(0, pa, data);
    const auto r = test_server::wait(*rd);
    const bool log_ok = take_common_log(lines);
    auto rd2 = srv.post(0, pa, data);
    const auto r2 = test_server::wait(*rd2);
    srv.stop();

    check(r.ok && r.tokens == tok_a, name + ": A completes with the tokens of A alone (" + (r.ok ? "ok" : r.err) + ")");
    if (!log_ok) {
        invalid(name + ": the common log was not read up to its marker: the log lines are not judged");
    } else {
        // the server's line about the failed call starts the same in every version of the server (the drafter logs the draws of the
        // failed call itself before it), so the drafts after it are counted also where drafting is not turned off
        int i_fail = -1;
        int n_off  = 0;
        int n_empty = 0;
        int n_hook = 0;
        int n_after = 0;
        for (int i = 0; i < (int) lines.size(); i++) {
            if (lines[i].find("LLAMA_TEST_DRAFT_FAIL: the draft decode call at step 1 returns -1") != std::string::npos) {
                n_hook++;
            }
            if (lines[i].find("a draft decode call of this request failed") != std::string::npos && i_fail < 0) {
                i_fail = i;
            }
            if (lines[i].find("it drafts no more and its draft memory is cleared") != std::string::npos) {
                n_off++;
                n_empty += lines[i].find("it drafts no more and its draft memory is cleared (empty)") != std::string::npos;
            }
            if (i_fail >= 0 && i > i_fail && lines[i].find("LLAMA_TEST_FLAG: seq 0: draws") != std::string::npos) {
                n_after++;
            }
        }
        printf("%s: %d hook lines, %d lines that turn drafting off (%d with an empty draft memory), the failed call at line %d, %d drafts of A after it\n",
                name.c_str(), n_hook, n_off, n_empty, i_fail, n_after);
        check(n_hook == 1 && n_off == 1 && n_empty == 1, name + ": the hook failed one draft call and one line turns drafting off for A, its draft memory empty");
        check(i_fail >= 0 && n_after == 0, string_format("%s: no draft of A after the failed draft call (%d)", name.c_str(), n_after));
    }
    check(r2.ok && r2.n_cache == 0 && r2.tokens == tok_a,
            string_format("%s: the next request of A on its slot reuses no token (%d cached) and gives the tokens of A alone (%s)", name.c_str(), r2.n_cache,
                r2.ok ? "ok" : r2.err.c_str()));
}

// fail-rep, fail-rep-group, fail-rep-alone: the slot of the batch settings ends while the batch is built (test hook LLAMA_TEST_BATCH_THROW)
static void run_fail_rep(const common_params & params_in, const std::string & name) {
    const bool group = name == "fail-rep-group";
    const bool alone = name == "fail-rep-alone";
    common_params params = base_params(params_in);
    params.sched_invariant = !alone;
    params.n_parallel      = group ? 3 : 2;

    const char * flag = getenv("LLAMA_TEST_FLAG");
    if (flag == nullptr || strcmp(flag, "1") != 0) {
        check(false, name + ": LLAMA_TEST_FLAG=1 (the test hook needs it)");
        return;
    }
    const std::string err = "got exception: LLAMA_TEST_BATCH_THROW: an exception after the slot joined the batch";
    auto data_n = [](int n, bool stream) {
        return json { { "n_predict", n }, { "temperature", 0.0 }, { "cache_prompt", true }, { "ignore_eos", true }, { "stream", stream },
            { "return_tokens", true } };
    };
    const int n_gen = 24;

    // each request alone, in a server of its own (no hook), in the slot of the run below
    auto alone_run = [&](int slot, const llama_tokens & prompt, int n, llama_tokens & tokens) {
        test_server srv;
        if (!srv.start(params)) {
            return false;
        }
        auto rd = srv.post(slot, prompt, data_n(n, false));
        const auto r = test_server::wait(*rd);
        tokens = r.tokens;
        srv.stop();
        return r.ok && (int) tokens.size() == n;
    };
    llama_tokens pa, pb, pu, tok_a, tok_b, tok_u;
    {
        llama_model_params mparams = llama_model_default_params();
        mparams.vocab_only = true;
        llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mparams);
        if (model == nullptr) {
            check(false, name + ": the vocabulary of the model loads");
            return;
        }
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        llama_model_free(model);
        pa = make_tokens(8, 91, n_vocab);
        pb = make_tokens(8, 92, n_vocab);
        pu = make_tokens(100, 93, n_vocab);
    }
    check((group || alone_run(0, pa, n_gen, tok_a)) && (alone || group || alone_run(1, pb, n_gen, tok_b)) && (!group || alone_run(2, pu, 16, tok_u)),
            name + ": the requests alone");

    setenv("LLAMA_TEST_BATCH_THROW", group ? "1" : "0", 1);
    test_server srv;
    const bool started = srv.start(params);
    unsetenv("LLAMA_TEST_BATCH_THROW");
    if (!started) {
        check(false, name + ": the server context loads the model");
        return;
    }

    if (group) {
        json data_p = data_n(n_gen, true);
        data_p["n_cmpl"] = 2;
        auto rds = srv.post_together({ { 0, pa, data_p }, { 2, pu, data_n(16, false) } });
        std::vector<int> ids(rds.front()->id_tasks.begin(), rds.front()->id_tasks.end());
        std::sort(ids.begin(), ids.end());
        const auto rp = test_server::read_members(*rds.front(), ids);
        const auto ru = test_server::wait(*rds.back());
        bool p_ok = rp.size() == 2;
        for (const auto & m : rp) {
            p_ok = p_ok && m.n_err == 1 && m.n_final == 0 && m.err == err;
            printf("%s: task %d of P: %d errors (%s), %d final\n", name.c_str(), m.id_task, m.n_err, m.err.c_str(), m.n_final);
        }
        printf("%s: U %s, %zu tokens\n", name.c_str(), ru.ok ? "ok" : ru.err.c_str(), ru.tokens.size());
        check(p_ok, name + ": P and its child each end with one error \"" + err + "\"");
        check(ru.ok && ru.tokens == tok_u, name + ": U completes with the tokens of U alone (" + (ru.ok ? "ok" : ru.err) + ")");
    } else {
        std::vector<std::tuple<int, llama_tokens, json>> reqs = { { 0, pa, data_n(n_gen, false) } };
        if (!alone) {
            reqs.emplace_back(1, pb, data_n(n_gen, false));
        }
        auto rds = srv.post_together(reqs);
        const auto ra = test_server::wait(*rds.front());
        printf("%s: A %s, %zu tokens\n", name.c_str(), ra.ok ? "ok" : ra.err.c_str(), ra.tokens.size());
        check(!ra.ok && ra.err == err, name + ": A ends with one error \"" + err + "\" (" + (ra.ok ? "ok" : ra.err) + ")");
        if (!alone) {
            const auto rb = test_server::wait(*rds.back());
            printf("%s: B %s, %zu tokens\n", name.c_str(), rb.ok ? "ok" : rb.err.c_str(), rb.tokens.size());
            check(rb.ok && rb.tokens == tok_b, name + ": B completes with the tokens of B alone (" + (rb.ok ? "ok" : rb.err) + ")");
        }
    }
    if (!group) {
        auto rd = srv.post(0, pa, data_n(n_gen, false));
        const auto r = test_server::wait(*rd);
        check(r.ok && r.n_cache == 0 && r.tokens == tok_a,
                string_format("%s: the next request of A on its slot reuses no token (%d cached) and gives the tokens of A alone (%s)", name.c_str(), r.n_cache,
                    r.ok ? "ok" : r.err.c_str()));
    }
    if (!alone) {
        auto rd = srv.post(1, make_tokens(30, 94, llama_vocab_n_tokens(srv.vocab)), data_prompt);
        check(test_server::wait(*rd).ok, name + ": the server completes the next request");
    }

    // the line about the slot of the batch settings is logged in the step of the failure, after the error of the failed request was sent:
    // the log is read after the responses above, which the server sends in later steps
    std::vector<std::string> lines;
    const bool log_ok = take_common_log(lines);

    if (!log_ok) {
        invalid(name + ": the common log was not read up to its marker: the log lines are not judged");
    } else {
        const std::string want = "the slot 0 of the batch settings ended while the batch was built, no slot of the batch is left";
        const int n_hook = count_lines(lines, string_format("LLAMA_TEST_BATCH_THROW: slot %d throws once when it joins the batch", group ? 1 : 0));
        const int n_rep  = count_lines(lines, "of the batch settings ended while the batch was built");
        const int n_want = count_lines(lines, want);
        printf("%s: %d hook lines, %d lines about the slot of the batch settings (%d \"%s\")\n", name.c_str(), n_hook, n_rep, n_want, want.c_str());
        check(n_hook == 1 && n_rep == 1 && n_want == 1, name + ": the hook was armed once and one line says that the slot of the batch settings ended");
    }
    srv.stop();
}

// a LoRA adapter of rank 4 on the weights names of the model file (F32 A and B from a fixed seed in [-1, 1), B times b_amp: 4 on the output
// head changes the greedy tokens of a generated test model), an aLoRA invoked by the tokens inv (a plain LoRA when inv is empty); false
// when the model file lacks a weight or a write fails
static bool write_alora(const std::string & path, const std::string & model_path, const llama_tokens & inv,
        const std::vector<std::string> & names = { "output.weight" }, float b_amp = 4.0f) {
    ggml_context * meta = nullptr;
    gguf_init_params gp = { /* .no_alloc = */ true, /* .ctx = */ &meta };
    gguf_context * gm = gguf_init_from_file(model_path.c_str(), gp);
    if (gm == nullptr) {
        return false;
    }
    const int64_t kid  = gguf_find_key(gm, "general.architecture");
    const std::string arch = kid >= 0 && gguf_get_kv_type(gm, kid) == GGUF_TYPE_STRING ? gguf_get_val_str(gm, kid) : "";
    std::vector<std::pair<int64_t, int64_t>> shapes;
    for (const auto & name : names) {
        const ggml_tensor * w = meta ? ggml_get_tensor(meta, name.c_str()) : nullptr;
        shapes.emplace_back(w ? w->ne[0] : 0, w ? w->ne[1] : 0);
    }
    gguf_free(gm);
    if (meta) {
        ggml_free(meta);
    }
    const int64_t r = 4;
    size_t n_data = 0;
    for (const auto & [n_in, n_out] : shapes) {
        if (n_in <= 0 || n_out <= 0) {
            return false;
        }
        n_data += (size_t) (n_in + n_out)*r*sizeof(float);
    }
    if (arch.empty() || names.empty()) {
        return false;
    }

    ggml_init_params ip = { 2*names.size()*ggml_tensor_overhead() + n_data + 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        return false;
    }
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.type", "adapter");
    gguf_set_val_str(g, "general.architecture", arch.c_str());
    gguf_set_val_str(g, "adapter.type", "lora");
    gguf_set_val_f32(g, "adapter.lora.alpha", (float) r);
    if (!inv.empty()) {
        std::vector<uint32_t> ids(inv.begin(), inv.end());
        gguf_set_arr_data(g, "adapter.alora.invocation_tokens", GGUF_TYPE_UINT32, ids.data(), ids.size());
    }
    uint32_t x = 4711;
    for (size_t k = 0; k < names.size(); k++) {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, shapes[k].first, r);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, r, shapes[k].second);
        ggml_format_name(a, "%s.lora_a", names[k].c_str());
        ggml_format_name(b, "%s.lora_b", names[k].c_str());
        for (ggml_tensor * t : { a, b }) {
            float * d = (float *) t->data;
            for (int64_t i = 0; i < ggml_nelements(t); i++) {
                x = x*1664525u + 1013904223u;
                d[i] = ((float) (x >> 8) / (float) (1u << 24) * 2.0f - 1.0f) * (t == b ? b_amp : 1.0f);
            }
        }
        gguf_add_tensor(g, a);
        gguf_add_tensor(g, b);
    }
    const bool ok = gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(ctx);
    return ok;
}

// the weights of the adapters of alora-live (and of LLAMA_TEST_SCHED_WRITE_ALORA), with B not enlarged: weights of the first layer that
// change the state of the prompt rows (an adapter on the output head changes the logits only and, enlarged, sets the tokens alone)
static const std::vector<std::string> k_alora_live_names = { "blk.0.attn_qkv.weight", "blk.0.ssm_out.weight", "blk.0.ffn_up_shexp.weight" };
static const float                    k_alora_live_amp   = 1.0f;

// alora-fail: the scale of an aLoRA adapter that X turned off goes back to X only, not to the slot that took X's place in the batch
static void run_alora_fail(const common_params & params_in) {
    const std::string name = "alora-fail";
    common_params params = base_params(params_in);
    params.sched_invariant = true;
    params.n_parallel      = 2;

    const char * flag = getenv("LLAMA_TEST_FLAG");
    if (flag == nullptr || strcmp(flag, "1") != 0) {
        check(false, name + ": LLAMA_TEST_FLAG=1 (the test hook needs it)");
        return;
    }

    int n_vocab = 0;
    {
        llama_model_params mparams = llama_model_default_params();
        mparams.vocab_only = true;
        llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mparams);
        if (model == nullptr) {
            check(false, name + ": the vocabulary of the model loads");
            return;
        }
        n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        llama_model_free(model);
    }
    // X: 16 tokens, the invocation (2 tokens), 2 tokens; the invocation starts at 16, the tokens before it are not cached
    const llama_tokens inv = make_tokens(2, 97, n_vocab);
    llama_tokens px = make_tokens(16, 95, n_vocab);
    px.insert(px.end(), inv.begin(), inv.end());
    const llama_tokens px_tail = make_tokens(2, 96, n_vocab);
    px.insert(px.end(), px_tail.begin(), px_tail.end());
    const llama_tokens py = make_tokens(8, 98, n_vocab);

    const std::string path = (std::filesystem::temp_directory_path() / string_format("test-server-sched-alora-%d.gguf", (int) getpid())).string();
    if (!write_alora(path, params.model.path, inv)) {
        check(false, name + ": the aLoRA adapter of the model is written (" + path + ")");
        return;
    }
    // loaded with scale 0: a request without "lora" does not use it
    params.lora_adapters = { { path, 0.0f, "", "", nullptr } };

    const int n_gen = 24;
    auto data_n = [](int n) {
        return json { { "n_predict", n }, { "temperature", 0.0 }, { "cache_prompt", true }, { "ignore_eos", true }, { "return_tokens", true } };
    };
    json data_x = data_n(n_gen);
    data_x["lora"] = json::array({ json { { "id", 0 }, { "scale", 1.0 } } });
    const json data_y = data_n(n_gen);

    // each request alone, in a server of its own (no hook), in the slot of the run below
    auto alone_run = [&](int slot, const llama_tokens & prompt, const json & data, llama_tokens & tokens) {
        test_server srv;
        if (!srv.start(params)) {
            return false;
        }
        auto rd = srv.post(slot, prompt, data);
        const auto r = test_server::wait(*rd);
        tokens = r.tokens;
        srv.stop();
        return r.ok && (int) tokens.size() == n_gen;
    };
    llama_tokens tok_x, tok_x_plain, tok_y;
    check(alone_run(0, px, data_x, tok_x) && alone_run(0, px, data_y, tok_x_plain) && alone_run(1, py, data_y, tok_y), name + ": the requests alone");
    check(tok_x != tok_x_plain, name + ": the adapter changes the tokens of X (X with its aLoRA adapter vs X without it)");

    // the log lines of the requests alone are not judged: the lines below are those of the server with the hook
    std::vector<std::string> lines;
    const bool log_start = take_common_log(lines);

    setenv("LLAMA_TEST_PROMPT_FAIL", "0", 1);
    test_server srv;
    const bool started = srv.start(params);
    unsetenv("LLAMA_TEST_PROMPT_FAIL");
    if (!started) {
        check(false, name + ": the server context loads the model");
        std::filesystem::remove(path);
        return;
    }

    const std::string err = "failed to process mtmd chunk";
    auto rds = srv.post_together({ { 0, px, data_x }, { 1, py, data_y } });
    const auto rx = test_server::wait(*rds.front());
    const auto ry = test_server::wait(*rds.back());
    printf("%s: X %s, %zu tokens; Y %s, %zu tokens\n", name.c_str(), rx.ok ? "ok" : rx.err.c_str(), rx.tokens.size(), ry.ok ? "ok" : ry.err.c_str(),
            ry.tokens.size());
    check(!rx.ok && rx.err == err, name + ": X ends with one error \"" + err + "\" (" + (rx.ok ? "ok" : rx.err) + ")");
    check(ry.ok && ry.tokens == tok_y, name + ": Y, the slot of the batch settings after X failed, completes with the tokens of Y alone (" +
            (ry.ok ? "ok" : ry.err) + ")");

    // the lines of the step of the failure are logged before the server sends the last token of Y, in a later step
    if (!log_start || !take_common_log(lines)) {
        invalid(name + ": the common log was not read up to its marker: the log lines are not judged");
    } else {
        const int n_armed = count_lines(lines, "LLAMA_TEST_PROMPT_FAIL: slot 0 fails once at the mtmd step of its prompt");
        int i_off  = -1;
        int i_hook = -1;
        int n_off  = 0;
        int n_hook = 0;
        for (size_t i = 0; i < lines.size(); i++) {
            if (lines[i].find("processing pre-alora tokens without the adapter") != std::string::npos && lines[i].find("id  0 |") != std::string::npos) {
                i_off = i_off < 0 ? (int) i : i_off;
                n_off++;
            }
            if (lines[i].find("LLAMA_TEST_PROMPT_FAIL: the mtmd step of the prompt fails") != std::string::npos) {
                i_hook = i_hook < 0 ? (int) i : i_hook;
                n_hook++;
            }
        }
        const int n_on = count_lines(lines, "re-enabling alora with scale");
        printf("%s: %d hook lines, %d lines where X turns its adapter off (first at %d), %d failures of the hook (first at %d), %d lines that re-enable an adapter\n",
                name.c_str(), n_armed, n_off, i_off, n_hook, i_hook, n_on);
        check(n_armed == 1 && n_off == 1 && n_hook == 1 && i_off >= 0 && i_off < i_hook,
                name + ": the hook was armed once and failed X once, after X turned its adapter off");
        check(n_on == 0, name + ": no line re-enables an adapter (X ended, Y did not turn one off)");
    }

    auto rd = srv.post(0, px, data_x);
    const auto r2 = test_server::wait(*rd);
    check(r2.ok && r2.n_cache == 0 && r2.tokens == tok_x,
            string_format("%s: the next request of X on its slot reuses no token (%d cached) and gives the tokens of X alone (%s)", name.c_str(), r2.n_cache,
                r2.ok ? "ok" : r2.err.c_str()));
    srv.stop();
    std::filesystem::remove(path);
}

// alora-live: a prompt before its invocation does not share a batch with a live request whose adapter is on
static void run_alora_live(const common_params & params_in) {
    const std::string name = "alora-live";
    common_params params = base_params(params_in);
    params.sched_invariant = true;
    params.n_parallel      = 2;

    int n_vocab = 0;
    {
        llama_model_params mparams = llama_model_default_params();
        mparams.vocab_only = true;
        llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mparams);
        if (model == nullptr) {
            check(false, name + ": the vocabulary of the model loads");
            return;
        }
        n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        llama_model_free(model);
    }
    // G: the invocation first (no token before it); X: 16 tokens, the invocation, 2 tokens (the invocation at 16, nothing cached)
    const llama_tokens inv = make_tokens(2, 97, n_vocab);
    llama_tokens pg = inv;
    const llama_tokens pg_tail = make_tokens(6, 102, n_vocab);
    pg.insert(pg.end(), pg_tail.begin(), pg_tail.end());
    llama_tokens px = make_tokens(16, 95, n_vocab);
    px.insert(px.end(), inv.begin(), inv.end());
    const llama_tokens px_tail = make_tokens(2, 96, n_vocab);
    px.insert(px.end(), px_tail.begin(), px_tail.end());

    // adapter 0: the aLoRA; adapter 1: a plain LoRA with the same weights (the adapter on for every token); both loaded with scale 0
    const std::string dir = std::filesystem::temp_directory_path().string();
    const std::string path_a = dir + string_format("/test-server-sched-alora-live-%d.gguf", (int) getpid());
    const std::string path_p = dir + string_format("/test-server-sched-lora-live-%d.gguf", (int) getpid());
    if (!write_alora(path_a, params.model.path, inv, k_alora_live_names, k_alora_live_amp) ||
            !write_alora(path_p, params.model.path, {}, k_alora_live_names, k_alora_live_amp)) {
        check(false, name + ": the adapters of the model are written (" + path_a + ", " + path_p + ")");
        return;
    }
    params.lora_adapters = { { path_a, 0.0f, "", "", nullptr }, { path_p, 0.0f, "", "", nullptr } };

    const int n_gen_g = 64;
    const int n_gen_x = 24;
    // streamed with the top-4 probabilities of each token: a result is compared by its tokens and the bits of their probabilities
    auto data_n = [](int n, int id) {
        json d = { { "n_predict", n }, { "temperature", 0.0 }, { "n_probs", 4 }, { "cache_prompt", true }, { "ignore_eos", true },
                   { "stream", true }, { "return_tokens", true } };
        d["lora"] = json::array({ json { { "id", id }, { "scale", 1.0 } } });
        return d;
    };
    auto same = [](const test_server::stream_result & a, const test_server::stream_result & b) {
        if (!a.ok || !b.ok || a.toks.size() != b.toks.size()) {
            return false;
        }
        for (size_t i = 0; i < a.toks.size(); i++) {
            if (a.toks[i].tok != b.toks[i].tok || a.toks[i].prob != b.toks[i].prob || a.toks[i].probs != b.toks[i].probs ||
                    a.toks[i].probs.size() != 4) {
                return false;
            }
        }
        return true;
    };

    auto alone_run = [&](int slot, const llama_tokens & prompt, const json & data, int n, test_server::stream_result & res) {
        test_server srv;
        if (!srv.start(params)) {
            return false;
        }
        auto rd = srv.post(slot, prompt, data);
        test_server::read_stream(*rd, res);
        srv.stop();
        return res.ok && (int) res.toks.size() == n;
    };
    test_server::stream_result ref_g, ref_x, ref_x_plain;
    check(alone_run(0, pg, data_n(n_gen_g, 0), n_gen_g, ref_g) && alone_run(1, px, data_n(n_gen_x, 0), n_gen_x, ref_x) &&
            alone_run(1, px, data_n(n_gen_x, 1), n_gen_x, ref_x_plain), name + ": the requests alone");
    check(ref_x.ok && ref_x_plain.ok && !same(ref_x, ref_x_plain),
            name + ": the tokens before the invocation computed with the adapter change X (X with the aLoRA vs X with the plain LoRA, tokens and top-4 probabilities)");

    std::vector<std::string> lines;
    const bool log_start = take_common_log(lines);

    test_server srv;
    if (!srv.start(params)) {
        check(false, name + ": the server context loads the model");
        std::filesystem::remove(path_a);
        std::filesystem::remove(path_p);
        return;
    }
    // X arrives while G generates with its adapter on
    auto rd_g = srv.post(0, pg, data_n(n_gen_g, 0));
    int n_dec = 0;
    for (int i = 0; i < 5000 && n_dec < 1; i++) {
        const auto sl = srv.get_slots();
        n_dec = sl.size() > 0 && std::get<0>(sl[0]) ? std::get<2>(sl[0]) : 0;
        if (n_dec < 1) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    auto rd_x = srv.post(1, px, data_n(n_gen_x, 0));
    test_server::stream_result rg, rx;
    test_server::read_stream(*rd_g, rg);
    test_server::read_stream(*rd_x, rx);
    printf("%s: G had %d tokens when X was sent; G %s, %zu tokens; X %s, %zu tokens\n", name.c_str(), n_dec, rg.ok ? "ok" : rg.err.c_str(),
            rg.toks.size(), rx.ok ? "ok" : rx.err.c_str(), rx.toks.size());

    // the case holds only if X started its tokens before the invocation while G was generating (X's first step before G's release)
    if (!log_start || !take_common_log(lines)) {
        invalid(name + ": the common log was not read up to its marker: the log lines are not judged");
    } else {
        int i_x_off = -1;
        int i_g_end = -1;
        for (size_t i = 0; i < lines.size(); i++) {
            if (i_x_off < 0 && lines[i].find("processing pre-alora tokens without the adapter") != std::string::npos && lines[i].find("id  1 |") != std::string::npos) {
                i_x_off = (int) i;
            }
            if (i_g_end < 0 && lines[i].find("stop processing:") != std::string::npos && lines[i].find("id  0 |") != std::string::npos) {
                i_g_end = (int) i;
            }
        }
        const int n_wait = count_lines(lines, "the adapters of the batch differ from those of the tokens before the invocation, the slot waits");
        printf("%s: X turns its adapter off first at line %d, G ends at line %d, %d steps where X waits\n", name.c_str(), i_x_off, i_g_end, n_wait);
        if (i_x_off < 0 || i_g_end < 0 || i_x_off > i_g_end) {
            invalid(name + ": X did not start before the end of G: the case is not exercised");
        }
    }
    check(same(rg, ref_g), name + ": G completes with the tokens and probabilities of G alone (" + (rg.ok ? "ok" : rg.err) + ")");
    check(same(rx, ref_x), name + ": X, sent while G generates with its adapter on, completes with the tokens and probabilities of X alone (" +
            (rx.ok ? "ok" : rx.err) + ")");
    srv.stop();
    std::filesystem::remove(path_a);
    std::filesystem::remove(path_p);
}

int main(int argc, char ** argv) {
    common_params params;

    // the check lines reach the log of a run that is stopped by a timeout
    setvbuf(stdout, nullptr, _IOLBF, 0);

    // the ubatches of every context, see llama_batch_allocr
    set_env("LLAMA_BATCH_DEBUG", "1");

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }

    params.warmup = false;

    // LLAMA_TEST_SCHED_WRITE_ALORA=<path> (with LLAMA_TEST_SCHED_ALORA_INV=<token>,<token>...): writes the aLoRA adapter of alora-live for
    // the model of -m (no model is loaded) and exits, for a run of the case on another build or a device
    if (const char * out = getenv("LLAMA_TEST_SCHED_WRITE_ALORA")) {
        const char * inv_s = getenv("LLAMA_TEST_SCHED_ALORA_INV");
        llama_tokens inv;
        for (const char * p = inv_s ? inv_s : ""; *p; ) {
            char * end = nullptr;
            const long v = strtol(p, &end, 10);
            if (end == p || v < 0 || v > INT32_MAX || (*end != ',' && *end != '\0')) {
                inv.clear();
                break;
            }
            inv.push_back((llama_token) v);
            p = *end == ',' ? end + 1 : end;
        }
        const bool ok = !inv.empty() && write_alora(out, params.model.path, inv, k_alora_live_names, k_alora_live_amp);
        printf("LLAMA_TEST_SCHED_WRITE_ALORA: %s (%zu invocation tokens from \"%s\")\n", ok ? "written" : "NOT written", inv.size(), inv_s ? inv_s : "");
        return ok ? 0 : 2;
    }

    // a reference process of reuse / restore (run_ref()): only that reference
    for (int i = 0; i < argc; i++) {
        g_argv.emplace_back(argv[i]);
    }
    g_self = self_path(argc > 0 ? argv[0] : nullptr);
    if (const char * ref = getenv("LLAMA_TEST_SCHED_REF")) {
        const char * out = getenv("LLAMA_TEST_SCHED_REF_OUT");
        llama_backend_init();
        llama_log_set(log_callback, nullptr);
        int rc = out ? run_ref_child(params, ref, out) : 2;
        llama_backend_free();
        // LLAMA_TEST_SCHED_GPU: the gate lines of the servers of the reference bind too; a failed or missing binding fails the reference
        if (rc == 0 && sched_gpu() && (n_fail > 0 || n_invalid > 0)) {
            rc = n_fail > 0 ? 1 : 2;
        }
        return rc;
    }

    const char * sched = getenv("LLAMA_ARG_SCHED_INVARIANT");
    printf("LLAMA_ARG_SCHED_INVARIANT = %s\n", sched ? sched : "(unset)");

    // the server contexts of this test run on the CPU (test_server::start()): a fixture of the scheduler, not a production path
    const char * no_cuda = getenv("GGML_DISABLE_CUDA");
    if (sched_gpu()) {
        printf("fixture: LLAMA_TEST_SCHED_GPU, the server contexts on the devices of the command line (-ngl %d), GGML_DISABLE_CUDA = %s, model "
                "%s, --sched-invariant %s (as parsed): the class of each context is in its witness line\n", params.n_gpu_layers,
                no_cuda ? no_cuda : "(unset)", params.model.path.c_str(), params.sched_invariant ? "on" : "off");
    } else {
        printf("fixture: scheduler only, the server contexts on the CPU, GGML_DISABLE_CUDA = %s, model %s, --sched-invariant %s (as parsed): no "
                "result here is a result of a GPU or of a production CPU path\n", no_cuda ? no_cuda : "(unset)", params.model.path.c_str(),
                params.sched_invariant ? "on" : "off");
    }

    const std::vector<std::pair<std::string, std::function<void()>>> all_cases = {
        { "units",       [&]() { run_units(); } },
        { "chunks",      [&]() { run_chunks(base_params(params)); run_chunks(ladder_params(params)); } },
        { "verify",      [&]() { run_verify(params); } },
        { "kvfull",      [&]() { clog_case c("kvfull"); run_kvfull(params); } },
        { "verify-full", [&]() { { clog_case c("verify-full"); run_verify_full(params); } { clog_case c("verify-full-kept"); run_verify_full_kept(params); } } },
        { "abort",       [&]() { run_abort(params); } },
        { "fail-tail",   [&]() { run_fail_tail(params, { 0, 1, 2, 1 }, "fail-tail"); } },
        { "fail-group",  [&]() { run_fail_tail(params, { 0, 2, 3, 2 }, "fail-group"); } },
        { "fail-gen",    [&]() { run_fail_gen(params); } },
        { "fail-done",   [&]() { run_fail_done(params); } },
        { "fork",        [&]() { run_fork(params); } },
        { "o5",          [&]() { run_o5(params); run_o5_endpoint(params); run_o5_ladder(params); } },
        { "reuse",       [&]() { run_reuse(params); } },
        { "restore",     [&]() { run_restore(params); } },
        { "restore-xslot", [&]() { run_restore(params, true); } },
        { "gen",              [&]() { run_gen(params); } },
        { "fail-ub",          [&]() { run_fail_ub(params); } },
        { "fail-draft",       [&]() { run_fail_draft(params, true); } },
        { "fail-draft-split", [&]() { run_fail_draft(params, false); } },
        { "draft-full",       [&]() { clog_case c("draft-full"); run_draft_full(params); } },
        { "draft-decline",    [&]() { clog_case c("draft-decline"); run_draft_decline(params); } },
        { "capacity",         [&]() { clog_case c("capacity"); run_capacity(params); } },
        { "unusable",         [&]() { clog_case c("unusable"); run_unusable(params); } },
        { "unusable-exc",     [&]() { clog_case c("unusable-exc"); run_unusable_exc(params, UX_TARGET); } },
        { "unusable-exc-mirror", [&]() { clog_case c("unusable-exc-mirror"); run_unusable_exc(params, UX_MIRROR); } },
        { "nonstd-exc",       [&]() { clog_case c("nonstd-exc"); run_nonstd_exc(params); } },
        { "dual-exc",         [&]() { clog_case c("dual-exc"); run_dual_exc(params); } },
        { "diag-exc",         [&]() { clog_case c("diag-exc"); run_diag_exc(params); } },
        { "abort-evict",      [&]() { clog_case c("abort-evict"); run_abort_evict(params); } },
        { "group-dnp",        [&]() { clog_case c("group-dnp"); run_group_dnp(params); } },
        { "replay",           [&]() { srv_log_case c; run_replay(params); } },
        { "witness",          [&]() { srv_log_case c; run_witness(params); } },
        { "busy",             [&]() { srv_log_case c; run_busy(params); } },
        { "fail-exc",         [&]() { run_fail_exc(params, true); } },
        { "fail-exc-off",     [&]() { run_fail_exc(params, false); } },
        { "fail-exc-mirror",  [&]() { run_fail_exc(params, true, true); } },
        { "fail-draft-exc",   [&]() { run_fail_draft_exc(params); } },
        { "abort-off",        [&]() { run_abort_off(params); } },
        { "group-full",       [&]() { run_group_full(params); } },
        { "fail-draft-off",   [&]() { clog_case c("fail-draft-off"); run_fail_draft_off(params); } },
        { "fail-rep",         [&]() { clog_case c("fail-rep"); run_fail_rep(params, "fail-rep"); } },
        { "fail-rep-group",   [&]() { clog_case c("fail-rep-group"); run_fail_rep(params, "fail-rep-group"); } },
        { "fail-rep-alone",   [&]() { clog_case c("fail-rep-alone"); run_fail_rep(params, "fail-rep-alone"); } },
        { "alora-fail",       [&]() { clog_case c("alora-fail"); run_alora_fail(params); } },
        { "alora-live",       [&]() { clog_case c("alora-live"); run_alora_live(params); } },
    };

    // the cases that this platform cannot run (they are named, never run as a pass)
    auto unsupported = [](const std::string & name) {
        return !ref_supported && std::find(ref_cases.begin(), ref_cases.end(), name) != ref_cases.end();
    };
    if (!ref_supported) {
        printf("not supported on this platform (no process of their own for the references):");
        for (const auto & name : ref_cases) {
            printf(" %s", name.c_str());
        }
        printf("\n");
    }

    // LLAMA_TEST_SCHED_CASES=name,name,...: only these cases; an empty list, an unknown name or a case that this platform does not
    // support is an error, not a pass
    std::vector<std::string> want;
    if (const char * cases = getenv("LLAMA_TEST_SCHED_CASES")) {
        const std::string list = cases;
        for (size_t p = 0; p <= list.size(); ) {
            const size_t q = std::min(list.find(',', p), list.size());
            const std::string name = list.substr(p, q - p);
            const bool known = std::any_of(all_cases.begin(), all_cases.end(), [&](const auto & c) { return c.first == name; });
            if (!known) {
                printf("LLAMA_TEST_SCHED_CASES = \"%s\": unknown case \"%s\"\nFAILED\n", cases, name.c_str());
                return 2;
            }
            if (unsupported(name)) {
                printf("LLAMA_TEST_SCHED_CASES = \"%s\": case \"%s\" is not supported on this platform\nFAILED\n", cases, name.c_str());
                return 2;
            }
            want.push_back(name);
            p = q + 1;
        }
    } else {
        for (const auto & c : all_cases) {
            // restore-xslot is a part of restore: only when named
            if (!unsupported(c.first) && c.first != "restore-xslot") {
                want.push_back(c.first);
            }
        }
    }

    // LLAMA_TEST_SCHED_GPU runs the real model files: only the named cases that write none of them (restore-xslot; fail-tail and
    // fail-group, whose faults reach a device context through the per-ubatch poll of the abort callback); the full restore case writes
    // a relabeled copy of the model (relabel_arch)
    if (sched_gpu()) {
        static const std::vector<std::string> gpu_cases = { "restore-xslot", "fail-tail", "fail-group" };
        bool ok = getenv("LLAMA_TEST_SCHED_CASES") != nullptr && !want.empty();
        for (const auto & name : want) {
            ok = ok && std::find(gpu_cases.begin(), gpu_cases.end(), name) != gpu_cases.end();
        }
        if (!ok) {
            printf("LLAMA_TEST_SCHED_GPU runs only the cases named in LLAMA_TEST_SCHED_CASES from:");
            for (const auto & name : gpu_cases) {
                printf(" %s", name.c_str());
            }
            printf("\nFAILED\n");
            return 2;
        }
    }

    printf("cases:");
    for (const auto & c : all_cases) {
        if (std::find(want.begin(), want.end(), c.first) != want.end()) {
            printf(" %s", c.first.c_str());
        }
    }
    printf("\n");

    // the common log of a case that reads it, at debug level (the draft samples of the drafter are debug lines), in a file of that case
    const char * clog = getenv("LLAMA_TEST_SCHED_LOG");
    g_clog_base = clog ? clog : (std::filesystem::temp_directory_path() / string_format("test-server-sched-%lld.log", (long long) std::chrono::steady_clock::now().time_since_epoch().count())).string();
    printf("common log: %s.<case>\n", g_clog_base.c_str());

    llama_backend_init();
    llama_log_set(log_callback, nullptr);

    int n_run = 0;
    for (const auto & [name, run] : all_cases) {
        if (std::find(want.begin(), want.end(), name) == want.end()) {
            continue;
        }
        // a case that makes no check is an error, unless it said why it judged nothing (INVALID, missing evidence: not a FAIL)
        const int n_checks_before  = n_checks;
        const int n_invalid_before = n_invalid;
        run();
        if (n_checks == n_checks_before && n_invalid > n_invalid_before) {
            printf("%s: the case made no check, it is not judged (its INVALID above)\n", name.c_str());
        } else {
            check(n_checks > n_checks_before, name + ": the case made its checks");
        }
        n_run++;
    }

    llama_backend_free();

    // the files of the common log are removed when all is OK (each case closed its file at its end)
    if (clog == nullptr && n_fail == 0 && n_invalid == 0) {
        for (const auto & f : g_clog_files) {
            std::filesystem::remove(f);
        }
    }

    // a failed check (or no case run) counts first; else missing evidence makes the run INVALID
    const bool ok = n_fail == 0 && n_run > 0;
    printf("test-server-sched: %d cases\n", n_run);
    printf("test-server-sched: %d checks, %d failed\n", n_checks, n_fail);
    printf("%s\n", !ok ? "FAILED" : n_invalid > 0 ? "INVALID" : "ALL OK");
    return !ok ? 1 : n_invalid > 0 ? 2 : 0;
}
