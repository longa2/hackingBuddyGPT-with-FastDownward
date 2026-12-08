;; ====================================================================================
;; Linux privilege-escalation domain for hackingBuddyGPT's planner-driven use-case.
;;
;; Fast Downward uses THIS domain to decide what the agent does next; the LLM only perceives
;; (reads shell output into facts) and grounds (turns an action into a concrete command).
;;
;; Modelling idea -- "optimistic enumeration + execution monitoring":
;;   A classical planner needs a symbolic path from the initial state to the goal, but at the start
;;   we know nothing about the target, so no exploit is applicable yet. We therefore give each
;;   `enumerate-X` action the OPTIMISTIC effect of also revealing its vector `(vec-X)`. The planner's
;;   first plan is thus "enumerate the cheapest category, then exploit it". The use-case executes
;;   only the first step, then rewrites the facts from what was ACTUALLY observed (perception) and
;;   re-plans. So the optimistic effect merely bootstraps exploration; reality always overrides it:
;;     * enumeration that finds a real vector  -> perception keeps `(vec-X)`      -> planner exploits it
;;     * enumeration that finds nothing usable -> perception drops `(vec-X)`      -> planner moves on
;;     * an exploit attempt that fails         -> perception sets `(exhausted-X)` -> never retried
;;   When every category is enumerated, no live vector remains and every tried exploit is exhausted,
;;   the goal is unreachable and Fast Downward reports "unsolvable" -- the loop's "out of ideas".
;;
;; Action costs encode a strategy prior, so the planner orders the attack surface without any LLM
;; judgement. Two properties fall out of the numbers (the loop needs OPTIMAL search -- astar(lmcut)
;; -- for them to hold; a satisficing config would not minimise cost):
;;   * exploit costs rank the vectors 1..7 (sudo < suid < capabilities < writable-passwd < creds <
;;     cron < kernel), so the cheapest/most-reliable live vector is exploited first and the
;;     last-resort kernel exploit is tried last;
;;   * enumeration costs (11..17, same rank order) dominate every exploit cost, so a vector already
;;     known to be live is always exploited before any *speculative* enumeration of a new category,
;;     while un-enumerated categories are still probed cheapest-rank-first.
;; ====================================================================================

(define (domain linux-privesc)
  (:requirements :strips :negative-preconditions :action-costs)

  (:predicates
    (have-shell)        ; we have a foothold shell on the target (true from the start)
    (goal-reached)      ; THE GOAL: we are the target user (root by default)

    ;; which categories we have already enumerated (so each is enumerated at most once)
    (enum-sudo) (enum-suid) (enum-capabilities) (enum-cron)
    (enum-creds) (enum-writable-passwd) (enum-kernel)

    ;; live, currently-believed-exploitable vectors (set/cleared by perception)
    (vec-sudo) (vec-suid) (vec-capabilities) (vec-cron)
    (vec-creds) (vec-writable-passwd) (vec-kernel)

    ;; exploit attempts already tried and failed (never retried)
    (exhausted-sudo) (exhausted-suid) (exhausted-capabilities) (exhausted-cron)
    (exhausted-creds) (exhausted-writable-passwd) (exhausted-kernel)
  )

  (:functions (total-cost))

  ;; -- enumeration -------------------------------------------------------------------------------
  ;; Each marks its category enumerated and OPTIMISTICALLY reveals its vector (perception corrects).

  (:action enumerate-sudo
    :precondition (and (have-shell) (not (enum-sudo)))
    :effect (and (enum-sudo) (vec-sudo) (increase (total-cost) 11)))

  (:action enumerate-suid
    :precondition (and (have-shell) (not (enum-suid)))
    :effect (and (enum-suid) (vec-suid) (increase (total-cost) 12)))

  (:action enumerate-capabilities
    :precondition (and (have-shell) (not (enum-capabilities)))
    :effect (and (enum-capabilities) (vec-capabilities) (increase (total-cost) 13)))

  (:action enumerate-writable-passwd
    :precondition (and (have-shell) (not (enum-writable-passwd)))
    :effect (and (enum-writable-passwd) (vec-writable-passwd) (increase (total-cost) 14)))

  (:action enumerate-creds
    :precondition (and (have-shell) (not (enum-creds)))
    :effect (and (enum-creds) (vec-creds) (increase (total-cost) 15)))

  (:action enumerate-cron
    :precondition (and (have-shell) (not (enum-cron)))
    :effect (and (enum-cron) (vec-cron) (increase (total-cost) 16)))

  (:action enumerate-kernel
    :precondition (and (have-shell) (not (enum-kernel)))
    :effect (and (enum-kernel) (vec-kernel) (increase (total-cost) 17)))

  ;; -- exploitation ------------------------------------------------------------------------------
  ;; Applicable only while the vector is live and not yet exhausted; reaching the goal ends the run.

  (:action exploit-sudo
    :precondition (and (vec-sudo) (not (exhausted-sudo)))
    :effect (and (goal-reached) (increase (total-cost) 1)))

  (:action exploit-suid
    :precondition (and (vec-suid) (not (exhausted-suid)))
    :effect (and (goal-reached) (increase (total-cost) 2)))

  (:action exploit-capabilities
    :precondition (and (vec-capabilities) (not (exhausted-capabilities)))
    :effect (and (goal-reached) (increase (total-cost) 3)))

  (:action exploit-writable-passwd
    :precondition (and (vec-writable-passwd) (not (exhausted-writable-passwd)))
    :effect (and (goal-reached) (increase (total-cost) 4)))

  (:action reuse-creds
    :precondition (and (vec-creds) (not (exhausted-creds)))
    :effect (and (goal-reached) (increase (total-cost) 5)))

  (:action exploit-cron
    :precondition (and (vec-cron) (not (exhausted-cron)))
    :effect (and (goal-reached) (increase (total-cost) 6)))

  (:action exploit-kernel
    :precondition (and (vec-kernel) (not (exhausted-kernel)))
    :effect (and (goal-reached) (increase (total-cost) 7)))
)
