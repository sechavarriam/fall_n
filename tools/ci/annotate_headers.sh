#!/bin/sh
# SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

# Writes one GitHub error annotation per published header that failed to compile on its own,
# with the first errors of the compiler, from the Ninja log of the target
# all_verify_interface_header_sets. Annotations can be read without the job log, which needs
# admin rights on the repository.
#
# A log without a failed step gives one annotation with its last lines, since the step may have
# stopped before the first header.
#
# Usage: tools/ci/annotate_headers.sh <build-log>
log="$1"
if [ ! -f "$log" ]; then
  echo "::error title=header::no build log"
  exit 0
fi

# The runner cuts a message at 4096 characters, so each header shows at most 5 errors of 300.
# Only ASCII is kept, so that a character is a byte.
notes="$(LC_ALL=C awk '
    function flush_header() {
      if (header != "") print "::error title=header " header "::" (text == "" ? "no error line" : text)
      header = text = ""
      count = 0
    }
    { sub(/\r$/, ""); gsub(/[^ -~]/, "") }
    /^FAILED: / {
      flush_header()
      header = $0
      sub(/^FAILED: ([[]code=[0-9]+[]] )?/, "", header)
      sub(/ .*$/, "", header)
      sub(/^.*verify_interface_header_sets[^\/]*\//, "", header)
      sub(/[.](cxx|cpp)[.](o|obj)$/, "", header)
      next
    }
    /^[[][0-9]+\/[0-9]+[]] / { flush_header() }
    header != "" && /error: / && count < 5 {
      line = substr($0, 1, 300)
      gsub(/%/, "%25", line)
      text = text (count ? "%0A" : "") line
      count++
    }
    END { flush_header() }
  ' "$log")"
if [ -n "$notes" ]; then
  printf '%s\n' "$notes"
else
  tail -n 15 "$log" | LC_ALL=C awk '
    { sub(/\r$/, ""); gsub(/[^ -~]/, ""); line = substr($0, 1, 250); gsub(/%/, "%25", line) }
    { text = text (NR > 1 ? "%0A" : "") line }
    END { print "::error title=header::" text }'
fi
