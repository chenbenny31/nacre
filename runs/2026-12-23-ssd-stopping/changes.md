# Changes to part 3 before its run

Written 2026-12-23 after a rehearsal of 3 problems and before any reply of the run was read. The predictions stand as they were.

- **Stray fence.** The paper's prompt for function problems ends inside an open code fence. Without the chat format the base model closes it first, and the reply then starts with a fence that is not its own. Counted as part of the reply, it turned prose into a "code block" and closed one rehearsal reply at 2,406 tokens. The fence is now dropped, only where the prompt has an odd number of fences and the reply starts with one.
- **Seen in the rehearsal.** All 3 replies opened with "We are given" and 2 of 3 reached 12,288 tokens.
