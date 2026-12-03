#!/usr/bin/env bash
# Source after ROOT is set. Preserve user-maintained browser weight-license
# notices across build/setup scripts, including when a downstream helper writes
# a generated default over one or replaces one spelling with another.
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later

# Resolve core utilities before emsdk_env.sh (or another child setup script) can
# replace PATH. The EXIT handler must still work if the SDK script leaves PATH
# unusable, as some setup-error tests intentionally simulate.
GBF_WEIGHTS_LICENCE_CP="$(type -P cp || printf cp)"
GBF_WEIGHTS_LICENCE_RM="$(type -P rm || printf rm)"
GBF_WEIGHTS_LICENCE_MKDIR="$(type -P mkdir || printf mkdir)"
GBF_WEIGHTS_LICENCE_LN="$(type -P ln || printf ln)"
GBF_WEIGHTS_LICENCE_READLINK="$(type -P readlink || printf readlink)"
GBF_WEIGHTS_LICENCE_MKTEMP="$(type -P mktemp || printf mktemp)"
GBF_WEIGHTS_LICENCE_DIRNAME="$(type -P dirname || printf dirname)"


gbf_preserve_site_browser_weights_licences() {
  local model_dir="${ROOT:?ROOT must be set before sourcing this helper}/site-browser/models"
  [[ -d "$model_dir" ]] || return 0

  GBF_WEIGHTS_LICENCE_BACKUP="$("$GBF_WEIGHTS_LICENCE_MKTEMP" -d "${TMPDIR:-/tmp}/gbf-weights-licence.XXXXXX")"
  local any_original=0
  local name source target kind
  for name in WEIGHTS-LICENCE.md WEIGHTS-LICENSE.md; do
    source="$model_dir/$name"
    [[ -e "$source" || -L "$source" ]] || continue
    any_original=1
    if [[ -L "$source" ]]; then
      kind=symlink
      "$GBF_WEIGHTS_LICENCE_READLINK" -- "$source" > "$GBF_WEIGHTS_LICENCE_BACKUP/$name.link"
      target="$("$GBF_WEIGHTS_LICENCE_READLINK" -f -- "$source" 2>/dev/null || true)"
      printf '%s' "$target" > "$GBF_WEIGHTS_LICENCE_BACKUP/$name.target"
      if [[ -n "$target" && -f "$target" ]]; then
        "$GBF_WEIGHTS_LICENCE_CP" -pL -- "$source" "$GBF_WEIGHTS_LICENCE_BACKUP/$name.content"
      fi
    elif [[ -f "$source" ]]; then
      kind=file
      "$GBF_WEIGHTS_LICENCE_CP" -p -- "$source" "$GBF_WEIGHTS_LICENCE_BACKUP/$name.content"
    else
      # Preserve an unusual non-regular path without attempting to copy it.
      kind=other
    fi
    printf '%s\n' "$kind" > "$GBF_WEIGHTS_LICENCE_BACKUP/$name.kind"
  done
  printf '%s\n' "$any_original" > "$GBF_WEIGHTS_LICENCE_BACKUP/had_original"
  trap gbf_restore_site_browser_weights_licences EXIT
}

gbf_restore_site_browser_weights_licences() {
  [[ -n "${GBF_WEIGHTS_LICENCE_BACKUP:-}" && -d "$GBF_WEIGHTS_LICENCE_BACKUP" ]] || return 0
  local model_dir="$ROOT/site-browser/models"
  local name source kind target link
  for name in WEIGHTS-LICENCE.md WEIGHTS-LICENSE.md; do
    source="$model_dir/$name"
    if [[ ! -f "$GBF_WEIGHTS_LICENCE_BACKUP/$name.kind" ]]; then
      # Restore the original pair exactly if either spelling existed initially;
      # otherwise allow the exporter to create its standard default notice.
      local had_original
      IFS= read -r had_original < "$GBF_WEIGHTS_LICENCE_BACKUP/had_original"
      if [[ "$had_original" == 1 ]]; then
        "$GBF_WEIGHTS_LICENCE_RM" -f -- "$source"
      fi
      continue
    fi
    IFS= read -r kind < "$GBF_WEIGHTS_LICENCE_BACKUP/$name.kind"
    case "$kind" in
      file)
        "$GBF_WEIGHTS_LICENCE_MKDIR" -p -- "$model_dir"
        "$GBF_WEIGHTS_LICENCE_CP" -p -- "$GBF_WEIGHTS_LICENCE_BACKUP/$name.content" "$source"
        ;;
      symlink)
        IFS= read -r link < "$GBF_WEIGHTS_LICENCE_BACKUP/$name.link"
        IFS= read -r target < "$GBF_WEIGHTS_LICENCE_BACKUP/$name.target"
        "$GBF_WEIGHTS_LICENCE_RM" -f -- "$source"
        "$GBF_WEIGHTS_LICENCE_LN" -s -- "$link" "$source"
        if [[ -n "$target" && -f "$GBF_WEIGHTS_LICENCE_BACKUP/$name.content" ]]; then
          "$GBF_WEIGHTS_LICENCE_MKDIR" -p -- "$("$GBF_WEIGHTS_LICENCE_DIRNAME" "$target")"
          "$GBF_WEIGHTS_LICENCE_CP" -p -- "$GBF_WEIGHTS_LICENCE_BACKUP/$name.content" "$target"
        fi
        ;;
      other)
        ;;
    esac
  done
  "$GBF_WEIGHTS_LICENCE_RM" -rf -- "$GBF_WEIGHTS_LICENCE_BACKUP"
  unset GBF_WEIGHTS_LICENCE_BACKUP
}

gbf_preserve_site_browser_weights_licences
