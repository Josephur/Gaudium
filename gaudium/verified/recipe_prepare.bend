import Base
import lemmas.bend as G
import nat_lemmas.bend as L

# Readiness and queue observations are passed separately so removing any guard
# changes the law of the same function the server calls.
def rp_and1_false(b1: Bool) -> {Bool.and(b1, False{}) == False{} : Bool}:
  G.g_bool_and_false_r(b1)

def rp_and2_false(b1: Bool, b2: Bool) -> {Bool.and(b1, Bool.and(b2, False{})) == False{} : Bool}:
  match b1:
    case True{}: rp_and1_false(b2)
    case False{}: {==}

def rp_and3_false(b1: Bool, b2: Bool, b3: Bool) -> {Bool.and(b1, Bool.and(b2, Bool.and(b3, False{}))) == False{} : Bool}:
  match b1:
    case True{}: rp_and2_false(b2, b3)
    case False{}: {==}

def rp_and4_false(b1: Bool, b2: Bool, b3: Bool, b4: Bool) -> {Bool.and(b1, Bool.and(b2, Bool.and(b3, Bool.and(b4, False{})))) == False{} : Bool}:
  match b1:
    case True{}: rp_and3_false(b2, b3, b4)
    case False{}: {==}

def rp_and5_false(b1: Bool, b2: Bool, b3: Bool, b4: Bool, b5: Bool) -> {Bool.and(b1, Bool.and(b2, Bool.and(b3, Bool.and(b4, Bool.and(b5, False{}))))) == False{} : Bool}:
  match b1:
    case True{}: rp_and4_false(b2, b3, b4, b5)
    case False{}: {==}

def rp_and6_false(b1: Bool, b2: Bool, b3: Bool, b4: Bool, b5: Bool, b6: Bool) -> {Bool.and(b1, Bool.and(b2, Bool.and(b3, Bool.and(b4, Bool.and(b5, Bool.and(b6, False{})))))) == False{} : Bool}:
  match b1:
    case True{}: rp_and5_false(b2, b3, b4, b5, b6)
    case False{}: {==}

def rp_and7_false(b1: Bool, b2: Bool, b3: Bool, b4: Bool, b5: Bool, b6: Bool, b7: Bool) -> {Bool.and(b1, Bool.and(b2, Bool.and(b3, Bool.and(b4, Bool.and(b5, Bool.and(b6, Bool.and(b7, False{}))))))) == False{} : Bool}:
  match b1:
    case True{}: rp_and6_false(b2, b3, b4, b5, b6, b7)
    case False{}: {==}

def rp_and8_false(b1: Bool, b2: Bool, b3: Bool, b4: Bool, b5: Bool, b6: Bool, b7: Bool, b8: Bool) -> {Bool.and(b1, Bool.and(b2, Bool.and(b3, Bool.and(b4, Bool.and(b5, Bool.and(b6, Bool.and(b7, Bool.and(b8, False{})))))))) == False{} : Bool}:
  match b1:
    case True{}: rp_and7_false(b2, b3, b4, b5, b6, b7, b8)
    case False{}: {==}

def rp_and9_false(b1: Bool, b2: Bool, b3: Bool, b4: Bool, b5: Bool, b6: Bool, b7: Bool, b8: Bool, b9: Bool) -> {Bool.and(b1, Bool.and(b2, Bool.and(b3, Bool.and(b4, Bool.and(b5, Bool.and(b6, Bool.and(b7, Bool.and(b8, Bool.and(b9, False{}))))))))) == False{} : Bool}:
  match b1:
    case True{}: rp_and8_false(b2, b3, b4, b5, b6, b7, b8, b9)
    case False{}: {==}

def rp_and10_false(b1: Bool, b2: Bool, b3: Bool, b4: Bool, b5: Bool, b6: Bool, b7: Bool, b8: Bool, b9: Bool, b10: Bool) -> {Bool.and(b1, Bool.and(b2, Bool.and(b3, Bool.and(b4, Bool.and(b5, Bool.and(b6, Bool.and(b7, Bool.and(b8, Bool.and(b9, Bool.and(b10, False{})))))))))) == False{} : Bool}:
  match b1:
    case True{}: rp_and9_false(b2, b3, b4, b5, b6, b7, b8, b9, b10)
    case False{}: {==}

def recipe_idle_starts(+ready: Bool, +active: Nat, +waiting: Nat, +lanes: Nat, +claims: Nat, +save: Bool, +prefill: Bool, +owns: Bool, +external: Bool, +stopping: Bool, +quiet: Bool) -> Bool:
  Bool.and(ready, Bool.and(Nat.is_eq(active, 0n), Bool.and(Nat.is_eq(waiting, 0n), Bool.and(Nat.is_eq(lanes, 0n), Bool.and(Nat.is_eq(claims, 0n), Bool.and(Bool.not(save), Bool.and(Bool.not(prefill), Bool.and(owns, Bool.and(Bool.not(external), Bool.and(Bool.not(stopping), quiet))))))))))

# promise: Idle preparation starts only on a ready engine.
# catches: Drop the ready-engine test.
law recipe_idle_requires_ready_engine:
  for +active: Nat for +waiting: Nat for +lanes: Nat for +claims: Nat for +save: Bool for +prefill: Bool for +owns: Bool for +external: Bool for +stopping: Bool for +quiet: Bool
  {recipe_idle_starts(False{}, active, waiting, lanes, claims, save, prefill, owns, external, stopping, quiet) == False{} : Bool}

def recipe_idle_requires_ready_engine(active, waiting, lanes, claims, save, prefill, owns, external, stopping, quiet):
  {==}

# promise: Idle preparation never starts while a request is active.
# catches: Drop the active-request test.
law recipe_idle_yields_to_active:
  for +ready: Bool for +active: Nat for +waiting: Nat for +lanes: Nat for +claims: Nat for +save: Bool for +prefill: Bool for +owns: Bool for +external: Bool for +stopping: Bool for +quiet: Bool
  {recipe_idle_starts(ready, 1n+active, waiting, lanes, claims, save, prefill, owns, external, stopping, quiet) == False{} : Bool}

def recipe_idle_yields_to_active(ready, active, waiting, lanes, claims, save, prefill, owns, external, stopping, quiet):
  rp_and1_false(ready)

# promise: Idle preparation never starts ahead of a waiting request.
# catches: Drop the foreground wait-ticket test.
law recipe_idle_yields_to_waiting:
  for +ready: Bool for +active: Nat for +waiting: Nat for +lanes: Nat for +claims: Nat for +save: Bool for +prefill: Bool for +owns: Bool for +external: Bool for +stopping: Bool for +quiet: Bool
  {recipe_idle_starts(ready, active, 1n+waiting, lanes, claims, save, prefill, owns, external, stopping, quiet) == False{} : Bool}

def recipe_idle_yields_to_waiting(ready, active, waiting, lanes, claims, save, prefill, owns, external, stopping, quiet):
  rp_and2_false(ready, Nat.is_eq(active, 0n))

# promise: Idle preparation never starts beside a running or waiting lane session.
# catches: Drop the lane-session test.
law recipe_idle_yields_to_lane_sessions:
  for +ready: Bool for +active: Nat for +waiting: Nat for +lanes: Nat for +claims: Nat for +save: Bool for +prefill: Bool for +owns: Bool for +external: Bool for +stopping: Bool for +quiet: Bool
  {recipe_idle_starts(ready, active, waiting, 1n+lanes, claims, save, prefill, owns, external, stopping, quiet) == False{} : Bool}

def recipe_idle_yields_to_lane_sessions(ready, active, waiting, lanes, claims, save, prefill, owns, external, stopping, quiet):
  rp_and3_false(ready, Nat.is_eq(active, 0n), Nat.is_eq(waiting, 0n))

# promise: Idle preparation never starts ahead of a card operation.
# catches: Drop the card-operation claim test.
law recipe_idle_yields_to_card_operations:
  for +ready: Bool for +active: Nat for +waiting: Nat for +lanes: Nat for +claims: Nat for +save: Bool for +prefill: Bool for +owns: Bool for +external: Bool for +stopping: Bool for +quiet: Bool
  {recipe_idle_starts(ready, active, waiting, lanes, 1n+claims, save, prefill, owns, external, stopping, quiet) == False{} : Bool}

def recipe_idle_yields_to_card_operations(ready, active, waiting, lanes, claims, save, prefill, owns, external, stopping, quiet):
  rp_and4_false(ready, Nat.is_eq(active, 0n), Nat.is_eq(waiting, 0n), Nat.is_eq(lanes, 0n))

# promise: Idle preparation never starts while a host-cache save is pending.
# catches: Drop the pending host-cache save test.
law recipe_idle_yields_to_host_save:
  for +ready: Bool for +active: Nat for +waiting: Nat for +lanes: Nat for +claims: Nat for +prefill: Bool for +owns: Bool for +external: Bool for +stopping: Bool for +quiet: Bool
  {recipe_idle_starts(ready, active, waiting, lanes, claims, True{}, prefill, owns, external, stopping, quiet) == False{} : Bool}

def recipe_idle_yields_to_host_save(ready, active, waiting, lanes, claims, prefill, owns, external, stopping, quiet):
  rp_and5_false(ready, Nat.is_eq(active, 0n), Nat.is_eq(waiting, 0n), Nat.is_eq(lanes, 0n), Nat.is_eq(claims, 0n))

# promise: Idle preparation never starts while a turn prefill is pending for the resident model.
# catches: Drop the pending turn prefill test.
law recipe_idle_yields_to_turn_prefill:
  for +ready: Bool for +active: Nat for +waiting: Nat for +lanes: Nat for +claims: Nat for +save: Bool for +owns: Bool for +external: Bool for +stopping: Bool for +quiet: Bool
  {recipe_idle_starts(ready, active, waiting, lanes, claims, save, True{}, owns, external, stopping, quiet) == False{} : Bool}

def recipe_idle_yields_to_turn_prefill(ready, active, waiting, lanes, claims, save, owns, external, stopping, quiet):
  rp_and6_false(ready, Nat.is_eq(active, 0n), Nat.is_eq(waiting, 0n), Nat.is_eq(lanes, 0n), Nat.is_eq(claims, 0n), Bool.not(save))

# promise: Idle preparation never starts without the server holding its card turn.
# catches: Drop the card-turn test.
law recipe_idle_requires_card_turn:
  for +ready: Bool for +active: Nat for +waiting: Nat for +lanes: Nat for +claims: Nat for +save: Bool for +prefill: Bool for +external: Bool for +stopping: Bool for +quiet: Bool
  {recipe_idle_starts(ready, active, waiting, lanes, claims, save, prefill, False{}, external, stopping, quiet) == False{} : Bool}

def recipe_idle_requires_card_turn(ready, active, waiting, lanes, claims, save, prefill, external, stopping, quiet):
  rp_and7_false(ready, Nat.is_eq(active, 0n), Nat.is_eq(waiting, 0n), Nat.is_eq(lanes, 0n), Nat.is_eq(claims, 0n), Bool.not(save), Bool.not(prefill))

# promise: Idle preparation never starts ahead of another card-queue member.
# catches: Drop the external waiter test.
law recipe_idle_yields_to_card_queue:
  for +ready: Bool for +active: Nat for +waiting: Nat for +lanes: Nat for +claims: Nat for +save: Bool for +prefill: Bool for +owns: Bool for +stopping: Bool for +quiet: Bool
  {recipe_idle_starts(ready, active, waiting, lanes, claims, save, prefill, owns, True{}, stopping, quiet) == False{} : Bool}

def recipe_idle_yields_to_card_queue(ready, active, waiting, lanes, claims, save, prefill, owns, stopping, quiet):
  rp_and8_false(ready, Nat.is_eq(active, 0n), Nat.is_eq(waiting, 0n), Nat.is_eq(lanes, 0n), Nat.is_eq(claims, 0n), Bool.not(save), Bool.not(prefill), owns)

# promise: Idle preparation never starts after shutdown is requested.
# catches: Drop the shutdown test.
law recipe_idle_stops_on_shutdown:
  for +ready: Bool for +active: Nat for +waiting: Nat for +lanes: Nat for +claims: Nat for +save: Bool for +prefill: Bool for +owns: Bool for +external: Bool for +quiet: Bool
  {recipe_idle_starts(ready, active, waiting, lanes, claims, save, prefill, owns, external, True{}, quiet) == False{} : Bool}

def recipe_idle_stops_on_shutdown(ready, active, waiting, lanes, claims, save, prefill, owns, external, quiet):
  rp_and9_false(ready, Nat.is_eq(active, 0n), Nat.is_eq(waiting, 0n), Nat.is_eq(lanes, 0n), Nat.is_eq(claims, 0n), Bool.not(save), Bool.not(prefill), owns, Bool.not(external))

# promise: Idle preparation never starts before the idle dwell elapses.
# catches: Drop the idle dwell test.
law recipe_idle_requires_dwell:
  for +ready: Bool for +active: Nat for +waiting: Nat for +lanes: Nat for +claims: Nat for +save: Bool for +prefill: Bool for +owns: Bool for +external: Bool for +stopping: Bool
  {recipe_idle_starts(ready, active, waiting, lanes, claims, save, prefill, owns, external, stopping, False{}) == False{} : Bool}

def recipe_idle_requires_dwell(ready, active, waiting, lanes, claims, save, prefill, owns, external, stopping):
  rp_and10_false(ready, Nat.is_eq(active, 0n), Nat.is_eq(waiting, 0n), Nat.is_eq(lanes, 0n), Nat.is_eq(claims, 0n), Bool.not(save), Bool.not(prefill), owns, Bool.not(external), Bool.not(stopping))

# promise: Idle preparation can run when all admission conditions are clear.
# catches: Return False{} even when all the guards pass.
law recipe_idle_can_progress:
  {recipe_idle_starts(True{}, 0n, 0n, 0n, 0n, False{}, False{}, True{}, False{}, False{}, True{}) == True{} : Bool}

def recipe_idle_can_progress():
  {==}

def recipe_eager_continues(+cancelled: Bool, +parking: Nat, +owns: Bool, +external: Bool, +stopping: Bool) -> Bool:
  Bool.and(Bool.not(cancelled), Bool.and(Nat.is_eq(parking, 0n), Bool.and(owns, Bool.and(Bool.not(external), Bool.not(stopping)))))

# promise: Eager preparation stops at a recipe boundary after its request is cancelled.
# catches: Drop the request cancellation test.
law recipe_eager_yields_to_cancel:
  for +parking: Nat for +owns: Bool for +external: Bool for +stopping: Bool
  {recipe_eager_continues(True{}, parking, owns, external, stopping) == False{} : Bool}

def recipe_eager_yields_to_cancel(parking, owns, external, stopping):
  {==}

# promise: Eager preparation stops at a recipe boundary for a park operation.
# catches: Drop the pending park test.
law recipe_eager_yields_to_park:
  for +cancelled: Bool for +parking: Nat for +owns: Bool for +external: Bool for +stopping: Bool
  {recipe_eager_continues(cancelled, 1n+parking, owns, external, stopping) == False{} : Bool}

def recipe_eager_yields_to_park(cancelled, parking, owns, external, stopping):
  rp_and1_false(Bool.not(cancelled))

# promise: Eager preparation stops at a recipe boundary if the server loses the card turn.
# catches: Drop the card-turn test.
law recipe_eager_requires_card_turn:
  for +cancelled: Bool for +parking: Nat for +external: Bool for +stopping: Bool
  {recipe_eager_continues(cancelled, parking, False{}, external, stopping) == False{} : Bool}

def recipe_eager_requires_card_turn(cancelled, parking, external, stopping):
  rp_and2_false(Bool.not(cancelled), Nat.is_eq(parking, 0n))

# promise: Eager preparation stops at a recipe boundary for another card-queue member.
# catches: Drop the external waiter test.
law recipe_eager_yields_to_card_queue:
  for +cancelled: Bool for +parking: Nat for +owns: Bool for +stopping: Bool
  {recipe_eager_continues(cancelled, parking, owns, True{}, stopping) == False{} : Bool}

def recipe_eager_yields_to_card_queue(cancelled, parking, owns, stopping):
  rp_and3_false(Bool.not(cancelled), Nat.is_eq(parking, 0n), owns)

# promise: Eager preparation stops at a recipe boundary for shutdown.
# catches: Drop the shutdown test.
law recipe_eager_stops_on_shutdown:
  for +cancelled: Bool for +parking: Nat for +owns: Bool for +external: Bool
  {recipe_eager_continues(cancelled, parking, owns, external, True{}) == False{} : Bool}

def recipe_eager_stops_on_shutdown(cancelled, parking, owns, external):
  rp_and4_false(Bool.not(cancelled), Nat.is_eq(parking, 0n), owns, Bool.not(external))

# promise: Eager preparation can run when all admission conditions are clear.
# catches: Return False{} even when all the guards pass.
law recipe_eager_can_progress:
  {recipe_eager_continues(False{}, 0n, True{}, False{}, False{}) == True{} : Bool}

def recipe_eager_can_progress():
  {==}

def recipe_dwell_elapsed(+elapsed: Nat, +delay: Nat) -> Bool:
  Nat.is_le(delay, elapsed)

# promise: The configured idle dwell has not elapsed when less time has passed.
# catches: Ignore the dwell duration and always allow progress.
law recipe_dwell_requires_delay:
  for +elapsed: Nat for +extra: Nat
  {recipe_dwell_elapsed(elapsed, Nat.add(elapsed, 1n+extra)) == False{} : Bool}

def recipe_dwell_requires_delay(elapsed, extra):
  G.g_nat_le_add_succ_false(elapsed, extra)

# promise: The idle dwell permits progress once the requested duration has elapsed.
# catches: Accept only at exactly the requested duration.
law recipe_dwell_reaches_delay:
  for +delay: Nat for +extra: Nat
  {recipe_dwell_elapsed(Nat.add(delay, extra), delay) == True{} : Bool}

def recipe_dwell_reaches_delay(delay, extra):
  L.nat_add_le_r(delay, extra)
