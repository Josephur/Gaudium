import Base

# Permission to submit from the host before collecting the preceding speculative result.
# Budget, stream depth and device bindings are checked separately by the caller.
def spec_submit_ready(defer: Bool, pending: Bool) -> Bool:
  match pending:
    case False{}: True{}
    case True{}: Bool.not(defer)

# promise: Deferred submission waits for the outstanding result.
# catches: always permit submission.
law spec_deferred_waits: for pending: Bool {Bool.and(spec_submit_ready(True{}, pending), pending) == False{} : Bool}
def spec_deferred_waits(pending):
  match pending:
    case False{}: {==}
    case True{}: {==}

# promise: An empty flight queue can make progress under either submission mode.
# catches: refuse every submission when deferral is enabled.
law spec_empty_can_submit: for defer: Bool {spec_submit_ready(defer, False{}) == True{} : Bool}
def spec_empty_can_submit(defer):
  {==}

# promise: Disabling deferral leaves the caller's normal scheduling permission intact.
# catches: require an empty queue even when deferral is disabled.
law spec_disabled_allows_pipeline: for pending: Bool {spec_submit_ready(False{}, pending) == True{} : Bool}
def spec_disabled_allows_pipeline(pending):
  match pending:
    case False{}: {==}
    case True{}: {==}
