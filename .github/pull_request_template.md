## What and why

<!-- What the change does and the property it protects. Link the issue it closes. -->

## Checklist

- [ ] A test pins the new behavior, and `ctest -L unit` passes.
- [ ] `clang-format --dry-run --Werror` passes on the changed C++ files.
- [ ] `tools/naming/check.py --strict` and `tools/lint/comments.py --strict` pass on the
      changed paths (docs/dev/style.md).
- [ ] New files carry the two SPDX lines, and `reuse lint` passes.
- [ ] CHANGELOG.md has an entry, marked **Changes results** if computed or written numbers
      can change.
- [ ] A change of a design rule comes with a decision record in docs/adr.
