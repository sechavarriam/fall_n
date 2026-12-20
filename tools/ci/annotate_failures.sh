#!/bin/sh
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

# Writes one GitHub error annotation per test that failed in the last ctest run of a build
# directory, with the lines of its output that explain the failure. Annotations can be read
# without the job log, which needs admin rights on the repository.
#
# Usage: tools/ci/annotate_failures.sh <build-dir>
build="$1"
failed="$build/Testing/Temporary/LastTestsFailed.log"
log="$build/Testing/Temporary/LastTest.log"
[ -f "$failed" ] && [ -f "$log" ] || exit 0

# Output of one test, as LastTest.log records it between "Output:" and "<end of output>".
output_of() {
  awk -v t="$1" '
    { sub(/\r$/, "") }
    /^[0-9]+\/[0-9]+ Test: / { cur = substr($0, index($0, "Test: ") + 6) }
    cur == t && /^Output:/ { getline; grab = 1; next }
    grab && /^<end of output>/ { grab = 0; cur = "" }
    grab { print }
  ' "$log"
}

# ctest on Windows writes both files with CRLF line ends; the carriage return is dropped, or
# it would end up inside the annotation title and the runner would not read the command.
while IFS=: read -r _ name; do
  name="$(printf '%s' "$name" | tr -d '\r')"
  [ -n "$name" ] || continue
  out="$(output_of "$name" | cut -c1-300)"
  body="$(printf '%s\n' "$out" \
    | grep -E -i -A2 'error|fail|assert|sanitizer|exception|terminate|what\(\)|segmentation|abort|timeout' \
    | head -n 40)"
  [ -n "$body" ] || body="$(printf '%s\n' "$out" | tail -n 20)"
  [ -n "$body" ] || body="no output recorded"
  msg="$(printf '%s' "$body" | head -c 3500 \
    | sed -e 's/%/%25/g' -e 's/\r/%0D/g' | awk 'BEGIN { ORS = "%0A" } { print }')"
  echo "::error title=ctest ${name}::${msg}"
done < "$failed"
exit 0
