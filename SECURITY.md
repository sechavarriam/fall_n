<!-- SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña -->
<!-- SPDX-License-Identifier: MPL-2.0 -->

# Security policy

## Supported versions

Security fixes go to the latest release of the 0.y series and to `main`. The frozen branch
`master` and the tag `campaigns-2026-09` keep the research code unchanged and receive no
fixes.

| Version | Supported |
|---|---|
| 0.1.x | yes |
| `master`, `campaigns-2026-09` | no |

## Reporting a vulnerability

Report a vulnerability privately through GitHub, not in a public issue: open the
**Security** tab of the repository and choose **Report a vulnerability**, or go to
https://github.com/sechavarriam/fall_n/security/advisories/new. The report stays visible
only to you and the maintainers.

Please include:

- the version or commit of fall_n, and the operating system, compiler, MPI and PETSc
  versions;
- the input or the smallest program that shows the problem;
- what an attacker can achieve with it.

The maintainers acknowledge the report on the same page, agree with you on a date for
disclosure, and publish an advisory with the fix.

## Scope

fall_n is a library that runs the models and reads the input files that its user gives it.
Input files that make a program read or write out of bounds, or that run code, are
vulnerabilities. A wrong result or an exception on a malformed input is an ordinary bug:
please report it as an issue.
