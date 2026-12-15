#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf '%s\n' 'Usage: check-docs.sh [--staged | --allowlist FILE] [DOCS_DIR] [--readme [FILE]] [--agents [FILE]]
       check-docs.sh [--staged] --readme-only [FILE] [--agents [FILE]]
       check-docs.sh [--staged] --agents-only [FILE] [--readme [FILE]]
       Line limits: --readme-warn N --readme-max N (defaults: 100, 150)
                    --agents-warn N --agents-max N (defaults: 60, 100)

Checks files under DOCS_DIR (default: docs) against DOCS_DIR/.docs-allowlist.
Scan mode checks the working tree: files git would track inside a git work
 tree, or every file outside git. --allowlist selects an external allowlist.
--staged reads the file list, allowlist, README, and AGENTS file from the git index.

--readme and --agents also check root doc line counts; --readme-only and
--agents-only skip the docs directory check. FILE defaults to README.md or
AGENTS.md in the current directory. Put DOCS_DIR first to use a default path in
combined mode. A count above warn prints [WARN]; a count above max prints [FAIL]
to stderr and fails.

Allowlist format: one pattern per line, relative to DOCS_DIR, optionally
followed by "# description". Lines starting with "#" are comments.
  *     matches within one path segment
  **/   matches zero or more directories
  ?     matches one character other than "/"

Exit status: 0 passed (including warnings), 1 check failed, 2 usage or setup error.'
}

die() {
  printf 'check-docs: %s\n' "$1" >&2
  exit 2
}

trim() {
  local s=$1
  s="${s#"${s%%[![:space:]]*}"}"
  s="${s%"${s##*[![:space:]]}"}"
  printf '%s' "$s"
}

repo_relative() {
  local segs=() kept=() seg IFS=/
  read -ra segs <<<"$1"
  for seg in ${segs[@]+"${segs[@]}"}; do
    case $seg in
      '' | .) ;;
      ..)
        ((${#kept[@]})) || return 1
        unset "kept[$((${#kept[@]} - 1))]"
        ;;
      *) kept+=("$seg") ;;
    esac
  done
  printf '%s' "${kept[*]+"${kept[*]}"}"
}

index_relative() {
  local path=$1 label=$2 raw_path cwd_prefix
  if [[ $path == /* ]]; then
    [[ $path == "$top" || $path == "$top"/* ]] ||
      die "$label is outside the repository: $path"
    raw_path=${path#"$top"}
  else
    cwd_prefix="$(git rev-parse --show-prefix)" || die 'cannot resolve the current directory in the repository'
    raw_path="$cwd_prefix/$path"
  fi
  repo_relative "$raw_path" || die "$label leaves the repository: $path"
}

line_limit() {
  [[ $2 =~ ^[0123456789]+$ ]] || die "$1 needs a non-negative integer"
  local value=${2#"${2%%[!0]*}"}
  printf '%s' "${value:-0}"
}

above() {
  local LC_ALL=C
  ((${#1} > ${#2})) || { ((${#1} == ${#2})) && [[ $1 > $2 ]]; }
}

check_line_limit() {
  local file=$1 label=$2 warn=$3 max=$4 path lines
  if [[ $staged == true ]]; then
    path="$(index_relative "$file" "$label path")" || exit 2
    lines="$(git -C "$top" cat-file blob ":$path" 2>/dev/null | awk 'END { print NR }')" ||
      die "cannot read staged $label: $path (stage it with git add)"
  else
    [[ -f $file ]] || die "$label not found: $file"
    lines="$(awk 'END { print NR }' <"$file")" || die "cannot read $label: $file"
  fi
  if above "$lines" "$max"; then
    printf '[FAIL] %s has %s lines; maximum is %s.\n' "$file" "$lines" "$max" >&2
    return 1
  fi
  if above "$lines" "$warn"; then
    printf '[WARN] %s has %s lines; target is %s or fewer (maximum %s).\n' \
      "$file" "$lines" "$warn" "$max"
  fi
}

glob_to_ere() {
  local glob=$1 out='' i=0 c
  while ((i < ${#glob})); do
    c=${glob:i:1}
    case $c in
      '*')
        if [[ ${glob:i+1:1} == '*' ]]; then
          if [[ ${glob:i+2:1} == '/' ]]; then
            out+='(.*/)?'
            i=$((i + 3))
          else
            out+='.*'
            i=$((i + 2))
          fi
          continue
        fi
        out+='[^/]*'
        ;;
      '?') out+='[^/]' ;;
      '.' | '+' | '(' | ')' | '|' | '^' | '$' | '{' | '}' | '[' | ']' | \\) out+="\\$c" ;;
      *) out+=$c ;;
    esac
    i=$((i + 1))
  done
  printf '^%s$' "$out"
}

docs_dir=''
allowlist=''
staged=false
skip_docs=false
readme=''
readme_warn=100
readme_max=150
readme_limit_set=false
agents=''
agents_warn=60
agents_max=100
agents_limit_set=false
while (($#)); do
  case $1 in
    --allowlist)
      (($# >= 2)) || die '--allowlist needs a file'
      allowlist=$2
      shift 2
      ;;
    --staged)
      staged=true
      shift
      ;;
    --readme | --readme-only)
      [[ -z $readme ]] || die 'use either --readme or --readme-only once'
      [[ $1 != --readme-only ]] || skip_docs=true
      shift
      readme=README.md
      if (($#)) && [[ $1 != -* ]]; then
        [[ -n $1 ]] || die 'README path must not be empty'
        readme=$1
        shift
      fi
      ;;
    --readme-warn | --readme-max)
      (($# >= 2)) || die "$1 needs a non-negative integer"
      if [[ $1 == --readme-warn ]]; then
        readme_warn="$(line_limit "$1" "$2")" || exit 2
      else
        readme_max="$(line_limit "$1" "$2")" || exit 2
      fi
      readme_limit_set=true
      shift 2
      ;;
    --agents | --agents-only)
      [[ -z $agents ]] || die 'use either --agents or --agents-only once'
      [[ $1 != --agents-only ]] || skip_docs=true
      shift
      agents=AGENTS.md
      if (($#)) && [[ $1 != -* ]]; then
        [[ -n $1 ]] || die 'AGENTS path must not be empty'
        agents=$1
        shift
      fi
      ;;
    --agents-warn | --agents-max)
      (($# >= 2)) || die "$1 needs a non-negative integer"
      if [[ $1 == --agents-warn ]]; then
        agents_warn="$(line_limit "$1" "$2")" || exit 2
      else
        agents_max="$(line_limit "$1" "$2")" || exit 2
      fi
      agents_limit_set=true
      shift 2
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    -*) die "unknown option: $1" ;;
    *)
      [[ -z $docs_dir ]] || die "only one DOCS_DIR is accepted, got extra: $1"
      docs_dir=$1
      shift
      ;;
  esac
done
[[ $docs_dir != *[[:cntrl:]]* ]] || die 'DOCS_DIR must not contain control characters such as newlines'
[[ $allowlist != *[[:cntrl:]]* ]] || die '--allowlist path must not contain control characters such as newlines'
[[ $readme != *[[:cntrl:]]* ]] || die 'README path must not contain control characters such as newlines'
[[ $agents != *[[:cntrl:]]* ]] || die 'AGENTS path must not contain control characters such as newlines'
if [[ $skip_docs == true && ( -n $docs_dir || -n $allowlist ) ]]; then
  die '--readme-only and --agents-only do not accept DOCS_DIR or --allowlist'
fi
[[ $readme_limit_set != true || -n $readme ]] || die 'README limits require --readme or --readme-only'
[[ $agents_limit_set != true || -n $agents ]] || die 'AGENTS limits require --agents or --agents-only'
if above "$readme_warn" "$readme_max"; then
  die '--readme-warn must not exceed --readme-max'
fi
if above "$agents_warn" "$agents_max"; then
  die '--agents-warn must not exceed --agents-max'
fi
if [[ $staged == true ]]; then
  [[ -z $allowlist ]] || die '--staged reads the allowlist from the index; do not combine it with --allowlist'
  top="$(git rev-parse --show-toplevel 2>/dev/null)" ||
    die '--staged needs a git work tree; run it inside the repository'
fi

root_doc_status=0
if [[ -n $readme ]]; then
  check_line_limit "$readme" 'README' "$readme_warn" "$readme_max" || root_doc_status=1
fi
if [[ -n $agents ]]; then
  check_line_limit "$agents" 'AGENTS' "$agents_warn" "$agents_max" || root_doc_status=1
fi
[[ $skip_docs != true ]] || exit "$root_doc_status"

docs_dir=${docs_dir:-docs}
docs_dir=${docs_dir%/}

tmp_dir="$(mktemp -d 2>/dev/null)" || die 'cannot create a temporary directory (check TMPDIR)'
trap 'rm -rf "$tmp_dir"' EXIT
allowlist_text="$tmp_dir/allowlist"
file_list="$tmp_dir/files"

missing_allowlist_hint="Create it with one glob per line, relative to $docs_dir, for example:
  */*-spec.md        # method spec
  */experiments.md   # experiment records
  */figures/*        # figures linked by specs or records
See the repo-docs skill or init-docs-check.sh --print allowlist."

index_prefix=''
if [[ $staged == true ]]; then
  repo_rel="$(index_relative "$docs_dir" 'docs directory')" || exit 2
  index_prefix=${repo_rel:+$repo_rel/}
  git --literal-pathspecs -C "$top" ls-files -z --cached -- "${repo_rel:-.}" >"$file_list" ||
    die "cannot list staged files under $docs_dir"
  allowlist=":${index_prefix}.docs-allowlist"
  git -C "$top" cat-file -e "$allowlist" 2>/dev/null || die "allowlist not staged: ${index_prefix}.docs-allowlist
Stage it with git add. $missing_allowlist_hint"
  git -C "$top" cat-file blob "$allowlist" >"$allowlist_text" ||
    die "cannot read staged allowlist ${index_prefix}.docs-allowlist"
else
  [[ -d $docs_dir ]] || die "docs directory not found: $docs_dir"
  allowlist=${allowlist:-$docs_dir/.docs-allowlist}
  [[ -f $allowlist ]] || die "allowlist not found: $allowlist
$missing_allowlist_hint"
  cat <"$allowlist" >"$allowlist_text" 2>/dev/null || die "cannot read allowlist: $allowlist"
  if git -C "$docs_dir" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git -C "$docs_dir" ls-files -z --cached --others --exclude-standard -- . >"$file_list" ||
      die "cannot list files under $docs_dir with git"
  else
    (cd "$docs_dir" && find . \( -type f -o -type l \) -print0) >"$file_list" ||
      die "cannot list files under $docs_dir"
  fi
fi

patterns=()
regexes=()
descriptions=()
while IFS= read -r line || [[ -n $line ]]; do
  line="$(trim "$line")"
  [[ -z $line || $line == '#'* ]] && continue
  pattern="$(trim "${line%%#*}")"
  description=''
  [[ $line == *'#'* ]] && description="$(trim "${line#*#}")"
  patterns+=("$pattern")
  regexes+=("$(glob_to_ere "$pattern")")
  descriptions+=("$description")
done <"$allowlist_text"

checked=0
violations=()
while IFS= read -r -d '' rel; do
  rel=${rel#./}
  rel=${rel#"$index_prefix"}
  if [[ $staged != true ]]; then
    [[ -e $docs_dir/$rel || -L $docs_dir/$rel ]] || continue
  fi
  [[ $rel == .docs-allowlist ]] && continue
  checked=$((checked + 1))
  allowed=false
  for re in ${regexes[@]+"${regexes[@]}"}; do
    if [[ $rel =~ $re ]]; then
      allowed=true
      break
    fi
  done
  [[ $allowed == true ]] || violations+=("$docs_dir/$rel")
done <"$file_list"

if ((${#violations[@]} == 0)); then
  printf 'check-docs: %d file(s) under %s/ match %s\n' "$checked" "$docs_dir" "$allowlist"
  exit "$root_doc_status"
fi

{
  printf 'check-docs: %d file(s) under %s/ are not in %s:\n' "${#violations[@]}" "$docs_dir" "$allowlist"
  printf '%s\n' "${violations[@]}" | LC_ALL=C sort -u | sed 's/^/  /'
  printf '\nAllowed file types (patterns relative to %s/):\n' "$docs_dir"
  if ((${#patterns[@]} == 0)); then
    printf '  (none: the allowlist has no patterns)\n'
  fi
  for i in ${patterns[@]+"${!patterns[@]}"}; do
    if [[ -n ${descriptions[i]} ]]; then
      printf '  %-28s %s\n' "${patterns[i]}" "${descriptions[i]}"
    else
      printf '  %s\n' "${patterns[i]}"
    fi
  done
  printf '\nRepository docs hold only what code and git cannot tell. Move plans, discussion,\n'
  printf 'and change summaries to GitHub issues and pull requests, or extend the allowlist.\n'
} >&2
exit 1
