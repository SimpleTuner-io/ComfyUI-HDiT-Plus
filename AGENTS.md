# ComfyUI-HDiT-Plus

## Privacy

- Treat tracked files, commit messages, PRs, issues, comments, releases, and
  shared artifacts as public. Check exported workflows and embedded image
  metadata for private prompts, local paths, and credentials.
- Use repository-relative paths and commands. Omit local usernames, hostnames,
  home and cache paths, private workspace paths, and personal names or email
  addresses in attribution trailers. Sanitize logs and screenshots before sharing.
- Before committing, inspect the staged diff and exact commit message. Before
  pushing or publishing, scan the outgoing changes and exact public text
  locally. Repeat after edits. If you cannot check the content, pause publication.
- If a privacy check finds local identity, never echo the match or offending
  line. Report only `Blocked: local machine identity was found in public text.`

## Code quality

- Reproduce bugs and verify the root cause. Keep fixes focused and preserve
  node identifiers, input names, and output order so saved workflows still load.
- Surface import and execution errors. Add fallbacks only when explicitly
  required. Keep `# type: ignore` narrow and explain why it is necessary.
- Use ComfyUI's device management. Require CUDA only for operations that
  depend on it.

## Testing

- Use Python's `unittest`. Run `python -m unittest discover -s tests -v -f`
  from the repository root with the Python environment used by ComfyUI.
- Add regression tests for fixes. Use small, deterministic tensors to check
  values, shapes, dtypes, and device placement where relevant.
- For changes to node registration or execution, load the node in ComfyUI and
  run a minimal workflow. Exercise affected accelerator paths on available
  hardware. For UI changes, verify the interaction in a real browser.
- Confirm the intended tests ran. Report skipped tests, empty test runs,
  and any behavior you could not verify.
