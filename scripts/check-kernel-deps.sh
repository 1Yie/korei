#!/usr/bin/env bash
# Keep the public agent-* names independent of the short source directories.
# Normal dependencies must stay free of the product and provider stacks.
set -euo pipefail

cd "$(dirname "$0")/.."

meta=$(cargo metadata --locked --no-deps --format-version 1)
fail=0
dirs=(ipc llm-core tool kernel testkit)
if [[ $(jq '.packages | length' <<<"$meta") -ne ${#dirs[@]} ]]; then
  echo "FAIL  workspace packages and kernel dependency rules differ"
  fail=1
fi
for dir in "${dirs[@]}"; do
  name="agent-$dir"
  case "$dir" in
    ipc|llm-core) allowed="" ;;
    tool|testkit) allowed="agent-llm-core" ;;
    kernel) allowed="agent-ipc agent-llm-core agent-tool" ;;
  esac
  if ! jq -e --arg n "$name" --arg dir "$dir" '
    def portable: split("\\") | join("/");
    ((.workspace_root | portable) + "/crates/" + $dir + "/Cargo.toml") as $path
    | any(.packages[]; .name == $n and (.manifest_path | portable) == $path)
  ' <<<"$meta" >/dev/null; then
    echo "FAIL  expected $name in crates/$dir"
    fail=1
    continue
  fi
  deps=$(jq -r --arg n "$name" '
    ([.packages[].name] | unique) as $ws
    | .packages[] | select(.name == $n)
    | [ .dependencies[]
        | select(.kind != "dev" and (.name as $d | $ws | index($d)))
        | .name ] | unique | join(" ")' <<<"$meta")
  for dep in $deps; do
    if [[ " $allowed " != *" $dep "* ]]; then
      echo "FAIL  $name -> $dep is outside the kernel closure (allowed: ${allowed:-none})"
      fail=1
    fi
  done
  tree=$(cargo tree --locked -p "$name" -e normal --prefix none | awk '{print $1}' | sort -u)
  for bad in rig-core reqwest keyring toml toml_edit; do
    if grep -qx "$bad" <<<"$tree"; then
      echo "FAIL  $name pulls in $bad"
      fail=1
    fi
  done
done

[[ $fail -eq 0 ]] && echo "kernel closure law: ok"
exit $fail
