#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
log=$(mktemp)
trap 'rm -f "$log"' EXIT
require_tests() {
  local name
  tee "$log"
  for name in "$@"; do
    if ! grep -Eq "^test $name \.\.\. ok$" "$log"; then
      echo "No passing test matching $name" >&2
      return 1
    fi
  done
}
nice -n 10 cargo test --locked -p agent-kernel --test compaction "$@" -- --format pretty --color never |
  require_tests split_prefix_keeps_all_fragments_and_commits_one_final_note \
    later_page_failure_never_publishes_an_intermediate_note \
    reserved_output_and_live_cost_cannot_displace_the_latest_tool_group \
    cancelling_either_kind_of_summary_never_starts_a_foreground_sample_or_suppresses_retry \
    routed_turn_compacts_before_select_using_the_foreground_budget_and_base_summarizer \
    live_threshold_slot_applies_on_the_next_round_and_recovers_from_poison
