#!/bin/sh
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

# Writes one GitHub notice annotation with the number of -Warray-bounds warnings of a Ninja
# build log and, at most 15, their distinct places. Annotations can be read without the job
# log, which needs admin rights on the repository.
#
# A place is the location of the warning when it lies in include/fall_n/, else the innermost
# include/fall_n/ frame of its "inlined from" chain. A chain without such a frame gives "no
# fall_n frame" with its innermost frame in the programs of the repository or, without one,
# with the location of the warning. Each place has its count and, below it, the target and the
# first line of its first warning.
#
# Usage: tools/ci/annotate_array_bounds.sh <build-log>
log="$1"
if [ ! -f "$log" ]; then
  echo "::notice title=array-bounds::no build log"
  exit 0
fi
count="$(grep -c -e '-Warray-bounds' "$log" 2>/dev/null || true)"
count="${count:-0}"
if [ "$count" -eq 0 ]; then
  echo "::notice title=array-bounds::0 warnings"
  exit 0
fi

# The runner cuts a message at 4096 characters. The list stops at 3900, before the escapes,
# which the runner undoes first. Only ASCII is kept, so that a character is a byte.
places="$(tr '\\' '/' < "$log" | LC_ALL=C awk '
    function place_in(line, pattern) {
      return match(line, pattern) ? substr(line, RSTART, RLENGTH) : ""
    }
    { sub(/\r$/, "") }
    /Building CXX object / {
      target = place_in($0, "CMakeFiles/[^/ ]+[.]dir/")
      sub(/^CMakeFiles\//, "", target)
      sub(/[.]dir\/$/, "", target)
    }
    /inlined from .* at / {
      frame = $0
      sub(/^.* at /, "", frame)
      if (library == "") library = place_in(frame, "include/fall_n/[^: ]+:[0-9]+")
      if (program == "") program = place_in(frame, "(tests|examples|bench)/[^: ]+:[0-9]+")
      next
    }
    /: (warning|error|note): / {
      if ($0 ~ /-Warray-bounds/) {
        place = place_in($0, "include/fall_n/[^: ]+:[0-9]+")
        if (place == "") place = library
        if (place == "") {
          own = place_in($0, "(tests|examples|bench)/[^: ]+:[0-9]+")
          if (own == "") own = program
          if (own == "") own = place_in($0, "[^:/ ]+/[^:/ ]+:[0-9]+")
          if (own == "") own = place_in($0, "[^:/ ]+:[0-9]+")
          place = "no fall_n frame, " own
        }
        if (!(place in seen)) {
          text = $0
          sub(/^.*: (warning|error|note): /, "", text)
          gsub(/[^ -~]/, "", text)
          first[place] = (target == "" ? "" : "[" target "] ") substr(text, 1, 160)
        }
        seen[place]++
      }
      library = program = ""
    }
    END { for (place in seen) printf "%d\t%s\t%s\n", seen[place], place, first[place] }
  ' | sort -t "$(printf '\t')" -k1,1nr -k2 | LC_ALL=C awk -F '\t' '
    { entry = $1 " " $2 "\n    " $3 "\n"; length_so_far += length(entry) }
    NR > 15 || length_so_far > 3900 { left++; next }
    { printf "%s", entry }
    END { if (left) printf "%d more places\n", left }
  ')"
encoded="$(printf '%s\n' "$places" | sed -e 's/%/%25/g' | awk '{ printf "%%0A%s", $0 }')"
echo "::notice title=array-bounds::${count} warnings${encoded}"
