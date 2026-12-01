# Security Policy

## Security Model and Scope

Devito is scientific computing software, not security software. It is designed for use by trusted users in trusted execution environments.

- Devito is a compiler that generates, compiles and executes arbitrary code, including calls to external libraries, by design.
- Devito does not provide sandboxing, isolation or other security boundaries.
- Applications exposing Devito to untrusted users or inputs are responsible for implementing appropriate security measures.
- Crashes, memory errors, numerical inaccuracies and resource consumption do not, in themselves, constitute security vulnerabilities.
- Vulnerabilities in dependencies, including those distributed through Docker images, are outside scope unless a security impact specific to Devito is demonstrated. Dependency updates are subject to compatibility and regression testing.

## Supported Versions

- Only reports affecting the latest stable release or the `main` branch may be considered.
- Fixes are not backported to previous releases.
- Security updates are not guaranteed.

## Reporting a Vulnerability

Devito does not solicit or request unsolicited security audits and does not operate a bug bounty programme.

Verified vulnerabilities must be reported through [GitHub private vulnerability reporting](https://github.com/devitocodes/devito/security/advisories/new).

Reports must include:

- The affected version.
- A minimal reproducible example.
- The prerequisites for exploitation.
- A demonstrated security impact beyond the privileges already available to the user.

Unverified reports, including unverified AI-generated findings and automated scanner output, are not accepted.

Suspected vulnerabilities must not be disclosed in public issues, pull requests, discussions, Slack channels or any other public forum. Reporters may make initial contact through public Slack channels but must not disclose vulnerability details there.

## Report Handling and Disclosure

- Reports are handled on a best-effort basis and at the discretion of the maintainers.
- No acknowledgement, response, remediation or timeframe is guaranteed.
- Unverified, incomplete, duplicate or out-of-scope reports may be closed without investigation or correspondence. Such reports must not be resubmitted without substantive new evidence or publicly presented as confirmed vulnerabilities.
- Public disclosure, including the publication of security advisories or CVEs, must be coordinated with the maintainers.
- No financial rewards are offered.
