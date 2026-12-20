# License Review Required Before Public Push

Before publishing this repository on GitHub and adding a final `LICENSE` file:

1. Inspect the `LICENSE` file in your pinned upstream `basalt` clone:
   - Repository: `https://github.com/jesdga/basalt`
   - Commit: `a4cfc94f798402d9895a55a68fdd3fafcc6ec429`
2. Confirm whether your patch modifications and standalone CUDA/PTX kernels (`ampere_split.hpp`, `ampere_split.cu`) are compatible with the upstream license terms (for example, MIT / Apache-2.0 vs copyleft obligations).
3. Add a matching `LICENSE` file at the repository root, update `NOTICE.md` if upstream requires retaining specific copyright headers, and remove `LICENSE.PENDING.md`.
4. Run the sanitization gate before `git push`:
   ```bash
   python3 scripts/audit_public_sanitization.py --root .
   ```
