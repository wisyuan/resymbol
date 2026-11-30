#!/usr/bin/env bash
# Source this file before running Lean/Lake in this workspace.
# It only selects an available binary directory; it downloads or builds nothing.
if [[ -x /workspace/.tools/lean-4.36.0-linux/bin/lean && -x /workspace/.tools/lean-4.36.0-linux/bin/lake ]]; then
  export PATH="/workspace/.tools/lean-4.36.0-linux/bin:$PATH"
elif command -v lean >/dev/null 2>&1 && command -v lake >/dev/null 2>&1; then
  :
else
  printf '%s\n' 'Lean and Lake were not found. Install the version pinned in lean-toolchain first.' >&2
  return 1 2>/dev/null || exit 1
fi
