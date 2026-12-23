# Slice 6 — Verified A2UI Negotiation Core
# Formally specifies and proves the decisions of the chat server's A2UI (agent-to-user-interface)
# opt-in:
#   - Whether a request gets the A2UI instructions (server switch, request opt-in, a catalog in
#     common), is refused, or is answered as plain text
#   - Where the instructions go in the conversation (appended to the leading system message, or a
#     new leading system message) and what that does to the message count
#   - How many of a request's catalog identifiers are examined

import Base
import lemmas.bend as G

# ============================================================================
# 1. Helper Nat lemmas (erased before Rust codegen)
# ============================================================================

def a2_le_refl(n: Nat) -> {True{} == Nat.is_le(n, n) : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      a2_le_refl(p)

def a2_le_succ(n: Nat) -> {Nat.is_le(n, 1n+n) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      a2_le_succ(p)

def a2_min_le_l(+a: Nat, +b: Nat) -> {Nat.is_le(Nat.min(a, b), a) == True{} : Bool}:
  match a b:
    case 0n _: {==}
    case 1n+ap 0n: {==}
    case 1n+ap 1n+bp:
      a2_min_le_l(ap, bp)

def a2_min_le_r(+a: Nat, +b: Nat) -> {Nat.is_le(Nat.min(a, b), b) == True{} : Bool}:
  match a b:
    case 0n _:
      match b:
        case 0n: {==}
        case 1n+_: {==}
    case 1n+ap 0n: {==}
    case 1n+ap 1n+bp:
      a2_min_le_r(ap, bp)

# ============================================================================
# 2. Opt-in Decision
# ============================================================================

type A2uiDecision is Data:
  A2Off{}
  A2Refused{}
  A2NoCatalog{}
  A2On{}

# requested: the request declares renderer capabilities
# enabled:   the server was started with A2UI on
# common:    one of the request's catalogs is one this server writes for
def a2ui_decide(requested: Bool, enabled: Bool, common: Bool) -> A2uiDecision:
  match requested:
    case False{}:
      A2Off{}
    case True{}:
      match enabled:
        case False{}:
          A2Refused{}
        case True{}:
          match common:
            case False{}:
              A2NoCatalog{}
            case True{}:
              A2On{}

# The A2UI instructions are added to the conversation.
def a2ui_injects(d: A2uiDecision) -> Bool:
  match d:
    case A2On{}:
      True{}
    case _:
      False{}

# The request is refused (it asked for what this server does not offer).
def a2ui_refuses(d: A2uiDecision) -> Bool:
  match d:
    case A2Refused{}:
      True{}
    case _:
      False{}

# The request runs, and the reply says its A2UI declaration was not applied.
def a2ui_notes(d: A2uiDecision) -> Bool:
  match d:
    case A2NoCatalog{}:
      True{}
    case _:
      False{}

# LAW 2.1: A request that does not ask for A2UI is never touched, whatever the server offers.
law a2ui_unrequested_is_off:
  for e: Bool
  for c: Bool
  {a2ui_decide(False{}, e, c) == A2Off{} : A2uiDecision}

def a2ui_unrequested_is_off(e, c):
  {==}

# LAW 2.2: The instructions are added exactly when the server offers A2UI, the request asked for
# it, and they share a catalog (a renderer never gets components it did not declare).
law a2ui_injects_iff_all:
  for +e: Bool
  for +r: Bool
  for +c: Bool
  {a2ui_injects(a2ui_decide(r, e, c)) == Bool.and(r, Bool.and(e, c)) : Bool}

def a2ui_injects_iff_all(e, r, c):
  match e r c:
    case True{} True{} True{}: {==}
    case True{} True{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} False{} False{}: {==}
    case False{} True{} True{}: {==}
    case False{} True{} False{}: {==}
    case False{} False{} True{}: {==}
    case False{} False{} False{}: {==}

# LAW 2.3: A request is refused exactly when it asks for A2UI on a server that has it off.
law a2ui_refuses_iff_disabled:
  for +e: Bool
  for +r: Bool
  for +c: Bool
  {a2ui_refuses(a2ui_decide(r, e, c)) == Bool.and(r, Bool.not(e)) : Bool}

def a2ui_refuses_iff_disabled(e, r, c):
  match e r c:
    case True{} True{} True{}: {==}
    case True{} True{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} False{} False{}: {==}
    case False{} True{} True{}: {==}
    case False{} True{} False{}: {==}
    case False{} False{} True{}: {==}
    case False{} False{} False{}: {==}

# LAW 2.4: A refused request never also gets the instructions.
law a2ui_refusal_never_injects:
  for +d: A2uiDecision
  {Bool.and(a2ui_refuses(d), a2ui_injects(d)) == False{} : Bool}

def a2ui_refusal_never_injects(d):
  match d:
    case A2Off{}: {==}
    case A2Refused{}: {==}
    case A2NoCatalog{}: {==}
    case A2On{}: {==}

# LAW 2.5: With A2UI on and asked for, the request always runs: with the instructions, or as
# plain text with a note (never silently, never refused).
law a2ui_enabled_request_runs:
  for +c: Bool
  {Bool.xor(a2ui_injects(a2ui_decide(True{}, True{}, c)), a2ui_notes(a2ui_decide(True{}, True{}, c))) == True{} : Bool}

def a2ui_enabled_request_runs(c):
  match c:
    case True{}: {==}
    case False{}: {==}

# ============================================================================
# 3. Placement of the Instructions
# ============================================================================

type A2uiPlace is Data:
  A2Append{}
  A2Insert{}

# A conversation that opens with a system message keeps one system message (the instructions are
# appended to it); otherwise a system message is put first.
def a2ui_place(first_is_system: Bool) -> A2uiPlace:
  match first_is_system:
    case True{}:
      A2Append{}
    case False{}:
      A2Insert{}

# Messages in the conversation after the instructions went in.
def a2ui_msg_count(n: Nat, p: A2uiPlace) -> Nat:
  match p:
    case A2Append{}:
      n
    case A2Insert{}:
      1n+n

# LAW 3.1: Appending keeps the message count.
law a2ui_append_keeps_count:
  for n: Nat
  {a2ui_msg_count(n, a2ui_place(True{})) == n : Nat}

