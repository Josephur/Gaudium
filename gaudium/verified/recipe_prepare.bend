import Base

# A resident engine may prepare one recipe under the card operation lock only when
# there is no foreground request, card operation, or shutdown asking it to yield.
def recipe_idle_starts(ready: Bool, busy: Bool) -> Bool:
  match ready busy:
    case True{} False{}: True{}
    case True{} True{}: False{}
    case False{} False{}: False{}
    case False{} True{}: False{}

# promise: An idle recipe cannot start when foreground work is active or waiting.
# catches: Let a ready engine start a recipe even when busy.
law recipe_idle_yields_to_foreground:
  for ready: Bool
  {recipe_idle_starts(ready, True{}) == False{} : Bool}

def recipe_idle_yields_to_foreground(ready):
  match ready:
    case True{}: {==}
    case False{}: {==}

# promise: An idle recipe cannot start without a ready engine.
# catches: Let an idle server start a recipe with no ready engine.
law recipe_idle_requires_ready_engine:
  for busy: Bool
  {recipe_idle_starts(False{}, busy) == False{} : Bool}

def recipe_idle_requires_ready_engine(busy):
  match busy:
    case True{}: {==}
    case False{}: {==}

# promise: A ready engine can prepare a recipe during idle time.
# catches: Return False{} for the ready, idle case.
law recipe_idle_can_progress:
  {recipe_idle_starts(True{}, False{}) == True{} : Bool}

def recipe_idle_can_progress():
  {==}
