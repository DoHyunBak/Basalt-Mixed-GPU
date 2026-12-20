# Security, Privacy, and Copyright Policy

We take security, privacy, copyright, and licensing seriously. If you spot any issue in this repository, **thank you sincerely for letting us know** — we will review and fix or remove affected material promptly.

## Reporting Security or Privacy Issues

If you discover a security vulnerability, container or shell-script safety issue, or accidental exposure of credentials or personal information:

1. Please **do not** open a public issue with sensitive details.
2. Report it privately using GitHub Private Vulnerability Reporting: open the repository **Security** tab and click **Report a vulnerability**.
3. If Private Vulnerability Reporting is unavailable, open a minimal issue asking for a private contact channel without pasting any sensitive data.

Thank you for helping keep the community safe.

## Reporting Copyright, License, or Attribution Issues

If you notice any missing attribution, inaccurate license label, outdated upstream link, trademark concern, or unintended code/snippet overlap:

- Please open a **GitHub Issue** describing the file path and what needs correction (or removal).
- We genuinely appreciate your feedback and will promptly update notices, fix attributions, or remove any material that should not be present.

## Scope & Non-Redistribution Guarantee

- `Basalt-Mixed-GPU` distributes standalone patch scripts, clean-room Ampere CUDA/PTX fallback kernels, hardened Compose templates, documentation, and benchmark scripts under the [MIT License](LICENSE).
- It does **not** redistribute upstream `basalt` source trees, compiled binaries, CUDA/NVIDIA runtime libraries, or model weights.
- Short verbatim patch anchors from `jesdga95/basalt` (MIT License) are attributed in [NOTICE.md](NOTICE.md).
- Releases are scanned with `scripts/audit_public_sanitization.py` prior to publication to guard against credential and personal-data leaks.
