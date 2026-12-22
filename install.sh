#!/bin/sh
# Download, verify, and install without gh or sudo. curl ... | sh
# Environment: VERSION, PREFIX, VORK_REPO, VORK_DOWNLOAD_BASE; VORK_SKIP_SETUP=1 skips `vork setup` (GPU-free CI);
# VORK_MODIFY_PATH=1 opts a custom PREFIX into startup-file edits; VORK_NO_MODIFY_PATH=1 always disables edits.
# Keep the call in a final compound command so a partial download cannot run it with missing arguments.
install_vork() {
set -eu
# npm delivers the archive tree and executable in separate exact-version packages.
if [ "${1:-}" = --npm-engine ]; then
    [ "$#" = 3 ] && [ -f "$2" ] && [ -d "$3" ] || exit 2
    [ -f "$3/vork" ] && return
    if ln "$2" "$3/vork" 2>/dev/null; then return; fi
    [ -f "$3/vork" ] && return
    scratch=$(mktemp -d "$3/.engine-XXXXXXXX")
    trap 'rm -rf "$scratch"' EXIT
    cp -p "$2" "$scratch/vork"
    mv -f "$scratch/vork" "$3/vork"
    return
fi
repo=${VORK_REPO:-voyager-so/vork}
# Default version is generated from Cargo.toml by scripts/sync-version.
version=${VERSION:-0.9.5}
default_prefix=$HOME/.local
prefix=${PREFIX:-"$default_prefix"}
# POSIX shell literals for copy/paste, including embedded quotes and $/backticks.
shell_quote() {
    printf "'"
    printf '%s' "$1" | sed "s/'/'\\\\''/g"
    printf "'"
}
dry_run=false
while [ "$#" -gt 0 ]; do
    case "$1" in
        --dry-run) dry_run=true; shift ;;
        --help) echo 'Usage: install.sh [--dry-run]'; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
case "$version" in *[!A-Za-z0-9._-]*|'') echo 'Invalid VERSION' >&2; exit 2;; esac
case "$(uname -s)-$(uname -m)" in
    Darwin-arm64)
        platform=darwin-arm64
        macos=$(sw_vers -productVersion 2>/dev/null || true)
        if ! awk -v v="$macos" 'BEGIN {split(v,a,"."); exit !(a[1] ~ /^[0-9]+$/ && a[1]>=15)}'; then
            # dist/macos-minimum.txt owns this floor: every packaged Mach-O file is built for and checked against it.
            echo "Requires Apple Silicon macOS 15+ (the deployment target of the packaged binaries and libraries); found ${macos:-unknown}. Nothing was downloaded." >&2
            exit 1
        fi ;;
    Linux-x86_64)
        platform=linux-x64
        glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')
        if ! awk -v v="$glibc" 'BEGIN {split(v,a,"."); exit !(a[1]>2 || (a[1]==2 && a[2]>=35))}'; then
            echo "Requires glibc 2.35+; found ${glibc:-unknown}" >&2; exit 1
        fi ;;
    *) echo 'Supported platforms: Apple Silicon macOS and Linux x64' >&2; exit 1 ;;
esac
archive="vork-${version}-${platform}.tar.gz"
# A release also carries the same tree as a smaller .tar.xz. Reading it needs the xz program, or a tar
# that decodes xz itself (bsdtar with liblzma, which macOS ships); otherwise the .tar.gz is used.
compact="vork-${version}-${platform}.tar.xz"
unxz=''
if command -v xz >/dev/null 2>&1; then unxz=xz
elif tar --version 2>/dev/null | grep liblzma >/dev/null; then unxz=tar; fi
base=${VORK_DOWNLOAD_BASE:-"https://github.com/$repo/releases/download/v$version"}
base=${base%/}
# A downloaded installer can accompany an archive; piped installs still download.
physical_dir() (
    CDPATH= cd -P -- "$1" && pwd -P && printf .
)
pwd_end='
.'
installer_dir=
if [ -f "$0" ]; then
    case "$0" in */*) script_parent=${0%/*} ;; *) script_parent=. ;; esac
    installer_dir=$(physical_dir "${script_parent:-/}")
    installer_dir=${installer_dir%"$pwd_end"}
fi
# A downloaded installer beside an archive installs that archive: the .tar.xz when it is there and readable.
bundled=''
if [ -n "$installer_dir" ]; then
    if [ -n "$unxz" ] && [ -f "$installer_dir/$compact" ]; then bundled=$compact
    elif [ -f "$installer_dir/$archive" ]; then bundled=$archive; fi
fi
if "$dry_run"; then
    if [ -n "$bundled" ]; then printf 'Archive: %s/%s\n' "$installer_dir" "$bundled"; source_base=$installer_dir
    elif [ -n "$unxz" ]; then printf 'Archive: %s/%s (or %s when the release has no .tar.xz)\n' "$base" "$compact" "$archive"; source_base=$base
    else printf 'Archive: %s/%s\n' "$base" "$archive"; source_base=$base; fi
    printf 'Checksums: %s/SHA256SUMS\nBinary: %s/bin/vork\n' "$source_base" "$prefix"
    exit 0
fi
refuse_path() {
    echo "Cannot install vork at $1. Choose another PREFIX, such as ~/.local/vork, or move the conflicting path." >&2
    exit 1
}
path_exists() { [ -e "$1" ] || [ -L "$1" ]; }
check_path_name() {
    case "$1" in *'
'*)
        echo 'Cannot install vork: PREFIX and its resolved directories must not contain a newline.' >&2
        exit 1 ;;
    esac
    if printf '%s\n' "$1" | LC_ALL=C grep -q '[[:cntrl:]]'; then
        echo 'Cannot install vork: PREFIX and its resolved directories must not contain control characters.' >&2
        exit 1
    fi
}
# Resolve the existing ancestor physically and append only missing directory components.
resolve_directory() (
    directory=$1
    while [ "$directory" != / ] && [ "${directory%/}" != "$directory" ]; do directory=${directory%/}; done
    if [ -d "$directory" ]; then
        physical=$(physical_dir "$directory") || refuse_path "$directory"
        physical=${physical%"$pwd_end"}
        check_path_name "$physical"
        printf '%s' "$physical"
    elif path_exists "$directory"; then
        printf 'Cannot install vork: %s is not a usable directory. Choose another PREFIX.\n' "$directory" >&2
        exit 1
    else
        name=${directory##*/}
        case "$name" in .|..) refuse_path "$directory" ;; esac
        parent=${directory%/*}
        parent=$(resolve_directory "${parent:-/}") || exit 1
        printf '%s/%s' "${parent%/}" "$name"
    fi
)
check_writable_directory() (
    directory=$1
    while ! path_exists "$directory"; do
        directory=${directory%/*}
        directory=${directory:-/}
    done
    if [ ! -d "$directory" ] || [ ! -w "$directory" ] || [ ! -x "$directory" ]; then
        printf 'Cannot install vork: %s needs a writable directory at %s. Choose another PREFIX.\n' "$1" "$directory" >&2
        exit 1
    fi
)
sha256_files() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum "$@"
    else shasum -a 256 "$@"; fi
}
sha256_stdin() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum | awk '{print $1}'
    else shasum -a 256 | awk '{print $1}'; fi
}
validate_manifest() {
    LC_ALL=C awk '
        NR == 1 { if ($0 != "vork") exit 1; next }
        NR == 2 { if ($0 != "vork-manifest 1") exit 1; next }
        {
            if ($0 ~ /[\001-\037\177]/) exit 1
            if (substr($0, 1, 2) == "D ") {
                if (substr($0, 3, 2) != "- ") exit 1
                rel = substr($0, 5)
            } else if (substr($0, 1, 2) == "F " || substr($0, 1, 2) == "L ") {
                h = substr($0, 3, 64)
                if (length(h) != 64 || h !~ /^[0-9a-f]+$/ || substr($0, 67, 1) != " ") exit 1
                rel = substr($0, 68)
            } else {
                exit 1
            }
            if (rel == "" || rel == ".vork-installed" || rel ~ /^\// || rel ~ /\/$/ || rel ~ /\/\//) exit 1
            if (rel == "." || rel == ".." || rel ~ /(^|\/)\.\.?(\/|$)/) exit 1
        }
        END { if (NR < 2) exit 1 }
    ' "$1"
}
manifest_tree() {
    [ -d "$1" ] && [ ! -L "$1" ] &&
        [ -f "$1/.vork-installed" ] && [ ! -L "$1/.vork-installed" ] && [ -r "$1/.vork-installed" ] &&
        validate_manifest "$1/.vork-installed"
}
safe_ancestors() {
    base=$1
    rel=$2
    case "$rel" in
        */*)
            parent=${rel%/*}
            cur=$base
            while :; do
                case "$parent" in
                    */*) seg=${parent%%/*}; parent=${parent#*/} ;;
                    *) seg=$parent; parent='' ;;
                esac
                cur="$cur/$seg"
                [ -d "$cur" ] && [ ! -L "$cur" ] || return 1
                [ -n "$parent" ] || break
            done ;;
    esac
    return 0
}
write_manifest() (
    tree=$1
    out=$2
    raw=$3
    CDPATH= cd -P -- "$tree" || exit 1
    nl='
'
    cr=$(printf '\r')
    if [ -n "$(find . ! -name . \( -name "*${nl}*" -o -name "*${cr}*" \) | awk 'NR == 1 { print "1"; exit }')" ]; then
        echo 'Unsafe archive path' >&2
        exit 1
    fi
    if command -v sha256sum >/dev/null 2>&1; then
        find . ! -name . ! -path ./.vork-installed ! -path '*\\*' -type f -exec sha256sum {} + > "$raw"
    else
        find . ! -name . ! -path ./.vork-installed ! -path '*\\*' -type f -exec shasum -a 256 {} + > "$raw"
    fi
    {
        printf 'vork\nvork-manifest 1\n'
        LC_ALL=C awk '
            {
                h = tolower(substr($0, 1, 64))
                sep = substr($0, 65, 4)
                rel = substr($0, 69)
                if (length(h) != 64 || h !~ /^[0-9a-f]+$/ || sep !~ /^ [ *]\.\// || rel == "") exit 1
                printf "F %s %s\n", h, rel
            }
        ' "$raw"
        find . ! -name . ! -path ./.vork-installed -path '*\\*' -type f | while IFS= read -r path; do
            rel=${path#./}
            digest=$(sha256_stdin < "$path") || exit 1
            digest=$(printf '%s' "$digest" | tr 'A-F' 'a-f')
            printf 'F %s %s\n' "$digest" "$rel"
        done
        find . ! -name . -type l | while IFS= read -r path; do
            rel=${path#./}
            target=$(readlink "$path" && printf .) || exit 1
            target=${target%"$pwd_end"}
            digest=$(printf '%s' "$target" | sha256_stdin) || exit 1
            digest=$(printf '%s' "$digest" | tr 'A-F' 'a-f')
            printf 'L %s %s\n' "$digest" "$rel"
        done
        find . ! -name . -type d | LC_ALL=C awk '
            {
                rel = substr($0, 3)
                if (rel == "") exit 1
                printf "D - %s\n", rel
            }
        '
    } > "$out"
    validate_manifest "$out"
)
reclaim_manifest() {
    tree=$1
    manifest=$tree/.vork-installed
    manifest_tree "$tree" || return 1
    reclaim_tmp=$(mktemp -d) || return 1
    (
        expected_normal=$reclaim_tmp/expected
        actual_normal=$reclaim_tmp/actual
        : > "$expected_normal"
        : > "$actual_normal"
        flush_hash_batch() {
            [ "$#" -gt 0 ] || return 0
            (CDPATH= cd -P -- "$tree" && sha256_files "$@") >> "$actual_normal"
        }
        set --
        while IFS= read -r line; do
            case "$line" in
                'F '*)
                    rest=${line#F }
                    expected_hash=${rest%% *}
                    rel=${rest#* }
                    if safe_ancestors "$tree" "$rel" && [ -f "$tree/$rel" ] && [ ! -L "$tree/$rel" ]; then
                        case "$rel" in
                            *\\*)
                                actual_hash=$(sha256_stdin < "$tree/$rel" | tr 'A-F' 'a-f') || continue
                                if [ "$actual_hash" = "$expected_hash" ]; then
                                    rm -f "$tree/$rel" 2>/dev/null || true
                                fi ;;
                            *)
                                printf '%s  ./%s\n' "$expected_hash" "$rel" >> "$expected_normal"
                                set -- "$@" "./$rel"
                                if [ "$#" -ge 200 ]; then
                                    flush_hash_batch "$@" || true
                                    set --
                                fi ;;
                        esac
                    fi ;;
            esac
        done < "$manifest"
        if [ "$#" -gt 0 ]; then
            flush_hash_batch "$@" || true
        fi
        LC_ALL=C awk '
            FNR == NR {
                h = substr($0, 1, 64)
                rel = substr($0, 69)
                exp_hash[rel] = h
                next
            }
            {
                h = tolower(substr($0, 1, 64))
                sep = substr($0, 65, 4)
                rel = substr($0, 69)
                if (length(h) == 64 && sep ~ /^ [ *]\.\// && (rel in exp_hash) && exp_hash[rel] == h) {
                    if (rel == "vork") has_vork = 1
                    else print rel
                }
            }
            END { if (has_vork) print "vork" }
        ' "$expected_normal" "$actual_normal" > "$reclaim_tmp/remove_files"
        set --
        defer_vork=false
        while IFS= read -r rel; do
            if safe_ancestors "$tree" "$rel" && [ -f "$tree/$rel" ] && [ ! -L "$tree/$rel" ]; then
                if [ "$rel" = vork ]; then
                    defer_vork=true
                else
                    set -- "$@" "$tree/$rel"
                    if [ "$#" -ge 200 ]; then
                        rm -f "$@" 2>/dev/null || true
                        set --
                    fi
                fi
            fi
        done < "$reclaim_tmp/remove_files"
        if [ "$#" -gt 0 ]; then
            rm -f "$@" 2>/dev/null || true
        fi
        if "$defer_vork" && [ -f "$tree/vork" ] && [ ! -L "$tree/vork" ]; then
            rm -f "$tree/vork" 2>/dev/null || true
        fi
        while IFS= read -r line; do
            case "$line" in
                'L '*)
                    rest=${line#L }
                    expected_hash=${rest%% *}
                    rel=${rest#* }
                    if safe_ancestors "$tree" "$rel" && [ -L "$tree/$rel" ]; then
                        target=$(readlink "$tree/$rel" && printf .) || continue
                        target=${target%"$pwd_end"}
                        actual_hash=$(printf '%s' "$target" | sha256_stdin | tr 'A-F' 'a-f') || continue
                        if [ "$actual_hash" = "$expected_hash" ]; then
                            rm -f "$tree/$rel" 2>/dev/null || true
                        fi
                    fi ;;
            esac
        done < "$manifest"
        LC_ALL=C awk 'substr($0, 1, 4) == "D - " { print substr($0, 5) }' "$manifest" | LC_ALL=C sort -r > "$reclaim_tmp/dirs"
        while IFS= read -r rel; do
            if safe_ancestors "$tree" "$rel" && [ -d "$tree/$rel" ] && [ ! -L "$tree/$rel" ]; then
                rmdir "$tree/$rel" 2>/dev/null || true
            fi
        done < "$reclaim_tmp/dirs"
    )
    status=$?
    rm -rf "$reclaim_tmp" || true
    [ "$status" = 0 ] || return 1
    extra=$(CDPATH= cd -P -- "$tree" && find . ! -name . ! -path ./.vork-installed | awk 'NR == 1 { print "1"; exit }')
    if [ -z "$extra" ]; then
        rm -f "$manifest" && rmdir "$tree"
        return $?
    fi
    return 0
}
vork_marker() {
    [ -f "$1" ] && [ ! -L "$1" ] && [ -r "$1" ] &&
        { validate_manifest "$1" ||
          LC_ALL=C awk '
              NR == 1 && $0 == "vork" { ok = 1; next }
              { ok = 0; exit 1 }
              END { exit !ok }
          ' < "$1"; }
}
legacy_sdk_manifest() {
    [ -f "$1" ] && [ ! -L "$1" ] && [ -r "$1" ] &&
        LC_ALL=C awk '
            BEGIN {
                for (i = 0; i < 10; i++) { digit[i ""] = 1; hex[i ""] = i }
                hex["a"] = 10; hex["b"] = 11; hex["c"] = 12; hex["d"] = 13; hex["e"] = 14; hex["f"] = 15
                hex["A"] = 10; hex["B"] = 11; hex["C"] = 12; hex["D"] = 13; hex["E"] = 14; hex["F"] = 15
                for (i = 1; i < 32; i++) ctrl[sprintf("%c", i)] = 1
                ctrl[sprintf("%c", 0)] = 1
            }
            {
                if (length(s) + length($0) + 1 > 1048576) { too_big = 1; exit 1 }
                s = (NR == 1 ? $0 : s "\n" $0)
            }
            function skip_ws(   c) {
                while (p <= n) {
                    c = substr(s, p, 1)
                    if (c == " " || c == "\t" || c == "\n" || c == "\r") p++
                    else break
                }
            }
            function parse_string(   out, too_long, c, ch, h1, h2, h3, h4, code) {
                if (substr(s, p, 1) != "\"") { err = 1; return 0 }
                p++
                out = ""
                too_long = 0
                while (p <= n) {
                    c = substr(s, p, 1)
                    p++
                    if (c == "\"") {
                        str_val = too_long ? "\377" : out
                        return 1
                    }
                    if (c == "\\") {
                        if (p > n) { err = 1; return 0 }
                        c = substr(s, p, 1)
                        p++
                        if (c == "\"" || c == "\\" || c == "/") ch = c
                        else if (c == "b" || c == "f" || c == "n" || c == "r" || c == "t") ch = "\377"
                        else if (c == "u") {
                            if (p + 3 > n) { err = 1; return 0 }
                            h1 = substr(s, p, 1); h2 = substr(s, p + 1, 1)
                            h3 = substr(s, p + 2, 1); h4 = substr(s, p + 3, 1)
                            if (!(h1 in hex) || !(h2 in hex) || !(h3 in hex) || !(h4 in hex)) { err = 1; return 0 }
                            p += 4
                            code = ((hex[h1] * 16 + hex[h2]) * 16 + hex[h3]) * 16 + hex[h4]
                            ch = (code >= 32 && code <= 126) ? sprintf("%c", code) : "\377"
                        } else {
                            err = 1; return 0
                        }
                    } else if (c in ctrl) {
                        err = 1; return 0
                    } else {
                        ch = c
                    }
                    if (!too_long) {
                        if (length(out) >= 32) too_long = 1
                        else out = out ch
                    }
                }
                err = 1
                return 0
            }
            function parse_number(   c) {
                if (substr(s, p, 1) == "-") p++
                if (p > n) { err = 1; return 0 }
                c = substr(s, p, 1)
                if (c == "0") {
                    p++
                } else if (c in digit) {
                    p++
                    while (p <= n && (substr(s, p, 1) in digit)) p++
                } else {
                    err = 1; return 0
                }
                if (p <= n && substr(s, p, 1) == ".") {
                    p++
                    if (p > n || !(substr(s, p, 1) in digit)) { err = 1; return 0 }
                    while (p <= n && (substr(s, p, 1) in digit)) p++
                }
                if (p <= n && (substr(s, p, 1) == "e" || substr(s, p, 1) == "E")) {
                    p++
                    if (p <= n && (substr(s, p, 1) == "+" || substr(s, p, 1) == "-")) p++
                    if (p > n || !(substr(s, p, 1) in digit)) { err = 1; return 0 }
                    while (p <= n && (substr(s, p, 1) in digit)) p++
                }
                return 1
            }
            function parse_array(depth,   c) {
                if (depth > 64) { err = 1; return 0 }
                p++
                skip_ws()
                if (p <= n && substr(s, p, 1) == "]") { p++; return 1 }
                while (1) {
                    if (!parse_value(depth + 1)) return 0
                    skip_ws()
                    if (p > n) { err = 1; return 0 }
                    c = substr(s, p, 1)
                    if (c == "]") { p++; return 1 }
                    if (c != ",") { err = 1; return 0 }
                    p++
                    skip_ws()
                }
            }
            function parse_object(depth, is_root,   c, k) {
                if (depth > 64) { err = 1; return 0 }
                p++
                skip_ws()
                if (p <= n && substr(s, p, 1) == "}") { p++; return 1 }
                while (1) {
                    if (p > n || substr(s, p, 1) != "\"") { err = 1; return 0 }
                    if (!parse_string()) return 0
                    k = str_val
                    skip_ws()
                    if (p > n || substr(s, p, 1) != ":") { err = 1; return 0 }
                    p++
                    skip_ws()
                    if (is_root && k == "name") {
                        if (p <= n && substr(s, p, 1) == "\"") {
                            if (!parse_string()) return 0
                            top_name = str_val
                            top_name_str = 1
                        } else {
                            if (!parse_value(depth + 1)) return 0
                            top_name = ""
                            top_name_str = 0
                        }
                    } else {
                        if (!parse_value(depth + 1)) return 0
                    }
                    skip_ws()
                    if (p > n) { err = 1; return 0 }
                    c = substr(s, p, 1)
                    if (c == "}") { p++; return 1 }
                    if (c != ",") { err = 1; return 0 }
                    p++
                    skip_ws()
                }
            }
            function parse_value(depth,   c) {
                if (p > n) { err = 1; return 0 }
                c = substr(s, p, 1)
                if (c == "\"") return parse_string()
                if (c == "{") return parse_object(depth, 0)
                if (c == "[") return parse_array(depth)
                if (c == "-" || (c in digit)) return parse_number()
                if (substr(s, p, 4) == "true") { p += 4; return 1 }
                if (substr(s, p, 5) == "false") { p += 5; return 1 }
                if (substr(s, p, 4) == "null") { p += 4; return 1 }
                err = 1
                return 0
            }
            END {
                if (too_big) exit 1
                n = length(s)
                p = 1
                skip_ws()
                if (p > n || substr(s, p, 1) != "{") exit 1
                if (!parse_object(0, 1) || err) exit 1
                skip_ws()
                if (p <= n) exit 1
                exit !(top_name_str && top_name == "@voyager-so/vork")
            }
        ' < "$1"
}
vork_tree() {
    [ -d "$1" ] && [ ! -L "$1" ] &&
        [ -f "$1/vork" ] && [ ! -L "$1/vork" ] &&
        { vork_marker "$1/.vork-installed" ||
          { [ -d "$1/sdk" ] && [ ! -L "$1/sdk" ] && legacy_sdk_manifest "$1/sdk/package.json"; }; }
}
launcher_matches() (
    [ -L "$launcher" ] || exit 1
    raw=$(readlink "$launcher" && printf .) || exit 1
    raw=${raw%"$pwd_end"}
    case "$raw" in
        ''|*/) exit 1 ;;
    esac
    base=${raw##*/}
    case "$base" in
        ''|.|..) exit 1 ;;
    esac
    case "$raw" in
        /*)
            cur=/
            case "${raw#/}" in
                */*) rest=${raw#/}; rest=${rest%/*} ;;
                *) rest='' ;;
            esac ;;
        */*)
            cur=$bin
            rest=${raw%/*} ;;
        *)
            cur=$bin
            rest='' ;;
    esac
    missing=false
    while [ -n "$rest" ]; do
        case "$rest" in
            */*) seg=${rest%%/*}; rest=${rest#*/} ;;
            *) seg=$rest; rest='' ;;
        esac
        case "$seg" in
            ''|.) continue ;;
            ..)
                if "$missing"; then exit 1; fi
                cur=$(physical_dir "${cur%/}/.." 2>/dev/null) || exit 1
                cur=${cur%"$pwd_end"} ;;
            *)
                if "$missing"; then
                    cur="${cur%/}/$seg"
                elif [ -d "${cur%/}/$seg" ]; then
                    cur=$(physical_dir "${cur%/}/$seg" 2>/dev/null) || exit 1
                    cur=${cur%"$pwd_end"}
                elif path_exists "${cur%/}/$seg"; then
                    exit 1
                else
                    missing=true
                    cur="${cur%/}/$seg"
                fi ;;
        esac
    done
    [ "${cur%/}/$base" = "$installed/vork" ]
)
owns_retirement() {
    [ -d "$pending" ] && [ ! -L "$pending" ] &&
        [ -f "$pending/owner" ] && [ ! -L "$pending/owner" ] &&
        grep -Fqx vork "$pending/owner"
}
refuse_retirement() {
    echo "Unrecognized installer backup at $pending. Move it out of the way and retry." >&2
    exit 1
}
save_retirement_slot() {
    # The receipt identifies the slot. Preserve it along with any other files.
    scratch=$(mktemp -d "$lib/.vork-slot.XXXXXX") || return 1
    mv "$pending" "$scratch/" || return 1
    echo "Files from the installer backup directory are kept at $scratch/.vork-previous." >&2
}
clear_retirement_slot() {
    path_exists "$pending" || return 0
    owns_retirement || return 1
    extra=$(CDPATH= cd -P -- "$pending" && find . ! -name . ! -path ./owner | awk 'NR == 1 { print "1"; exit }')
    if [ -z "$extra" ] && [ -f "$pending/owner" ] && [ ! -L "$pending/owner" ] &&
        [ "$(wc -c < "$pending/owner" | tr -d ' ')" = 5 ] &&
        [ "$(cat "$pending/owner"; printf .)" = "vork$pwd_end" ]; then
        rm -f "$pending/owner" && rmdir "$pending"
        return $?
    fi
    save_retirement_slot
}
save_retirement() {
    path_exists "$pending" || return 0
    owns_retirement || refuse_retirement
    if ! path_exists "$pending/vork"; then
        clear_retirement_slot
        return
    fi
    if ! vork_tree "$pending/vork" && ! manifest_tree "$pending/vork"; then
        refuse_retirement
    fi
    if manifest_tree "$pending/vork"; then
        for component in vdb usd; do
            if manifest_tree "$pending/vork/$component"; then
                reclaim_manifest "$pending/vork/$component" || true
            fi
        done
        reclaim_manifest "$pending/vork" || true
        if ! path_exists "$pending/vork"; then
            clear_retirement_slot
            return
        fi
    fi
    saved=$(mktemp -d "$lib/.vork-saved.XXXXXX") || return 1
    mv "$pending" "$saved/" || return 1
    for marker in "$saved/.vork-previous/vork/.vork-installed" \
        "$saved/.vork-previous/vork/vdb/.vork-installed" \
        "$saved/.vork-previous/vork/usd/.vork-installed"; do
        if [ -f "$marker" ] && [ ! -L "$marker" ] && validate_manifest "$marker"; then
            rm -f "$marker" 2>/dev/null || true
        fi
    done
    echo "Previous vork installation kept at $saved/.vork-previous/vork."
}
# Move a tree named vork to its live path without replacing a collision.
# mv -n can return success without moving anything.
publish_runtime() {
    mv -n "$1" "$lib/" && ! path_exists "$1"
}
check_destinations() {
    previous=''
    if path_exists "$launcher"; then launcher_matches || refuse_path "$launcher"; fi
    if path_exists "$installed"; then
        vork_tree "$installed" || refuse_path "$installed"
    fi
    if path_exists "$pending"; then
        owns_retirement || refuse_retirement
        if path_exists "$pending/vork"; then
            if path_exists "$installed"; then
                vork_tree "$pending/vork" || manifest_tree "$pending/vork" || refuse_retirement
            else
                vork_tree "$pending/vork" || refuse_retirement
            fi
        elif ! path_exists "$installed"; then refuse_retirement; fi
        return
    fi
    # v0.8.0 and the intervening installers used this backup layout.
    if path_exists "$installed"; then return; fi
    for backup in "$lib"/.vork-old.*; do
        if [ ! -L "$backup" ] && vork_tree "$backup/vork"; then
            [ -z "$previous" ] || refuse_path "$installed"
            previous=$backup
        fi
    done
}
recover_install() {
    if path_exists "$installed"; then
        save_retirement
        return
    fi
    if path_exists "$pending"; then
        owns_retirement && vork_tree "$pending/vork" || refuse_retirement
        publish_runtime "$pending/vork" || refuse_path "$installed"
        clear_retirement_slot
        return
    fi
    if [ -n "$previous" ]; then
        publish_runtime "$previous/vork" || refuse_path "$installed"
        rmdir "$previous" 2>/dev/null || true
    fi
}
# Preflight all install paths before creating directories, recovering or fetching.
# Default shell profiles use the original $HOME spelling. Validate it before
# resolving symlinks, and validate the physical directories in resolve_directory.
check_path_name "$prefix"
original_dir=$(physical_dir .) || refuse_path "$prefix"
original_dir=${original_dir%"$pwd_end"}
case "$prefix" in /*) ;; *) prefix="${original_dir%/}/$prefix" ;; esac
check_path_name "$prefix"
prefix=$(resolve_directory "$prefix")
[ "$prefix" != / ] || refuse_path "$prefix"
lib=$(resolve_directory "$prefix/lib")
bin=$(resolve_directory "$prefix/bin")
modify_path=true
if [ "${VORK_NO_MODIFY_PATH:-}" = 1 ] || { [ -n "${PREFIX:-}" ] && [ "${VORK_MODIFY_PATH:-}" != 1 ]; }; then
    modify_path=false
fi
path_bin=$prefix/bin
[ -n "${PREFIX:-}" ] || path_bin=$default_prefix/bin
path_separator=false
for directory in "$path_bin" "$bin"; do
    case "$directory" in *:*)
        if "$modify_path"; then
            printf "Cannot add %s to PATH because ':' is a PATH separator. Choose another PREFIX or set VORK_NO_MODIFY_PATH=1.\n" "$directory" >&2
            exit 1
        fi
        path_separator=true ;;
    esac
done
[ "$lib" != "$bin" ] || refuse_path "$bin/vork"
installed=${lib%/}/vork
launcher=${bin%/}/vork
pending=${lib%/}/.vork-previous
check_writable_directory "$lib"
check_writable_directory "$bin"
if [ -d "$lib" ] && [ ! -r "$lib" ]; then refuse_path "$lib"; fi

command -v curl >/dev/null 2>&1 || { echo 'vork install needs curl; install it and run this again.' >&2; exit 1; }
case "$platform" in
    darwin-*) lock_command=lockf ;;
    *) lock_command=flock ;;
esac
command -v "$lock_command" >/dev/null 2>&1 || { echo "vork install needs $lock_command for its install lock." >&2; exit 1; }

work=''
stage=''
link_stage=''
retired=''
publishing_runtime=false
publishing_launcher=false
lib_ancestor=$lib
while [ ! -d "$lib_ancestor" ]; do
    lib_ancestor=${lib_ancestor%/*}
    lib_ancestor=${lib_ancestor:-/}
done
if [ "$lib_ancestor" != "$lib" ]; then
    # With no library directory, only the launcher can be occupied. Check it
    # before creating the directory needed for the lock.
    if path_exists "$launcher"; then launcher_matches || refuse_path "$launcher"; fi
    mkdir -p "$lib"
fi
# Lock the physical library directory itself, including when lib is shared
# through a symlink. The kernel releases the lock on exit or interruption.
CDPATH= cd -P -- "$lib" || refuse_path "$lib"
exec 9<.
if [ "$lock_command" = lockf ]; then lockf -s -t 0 9 && locked=true || locked=false
else flock -n 9 && locked=true || locked=false; fi
if ! "$locked"; then
    printf 'Cannot lock %s: another vork installer may be using this PREFIX. Retry when it finishes.\n' "$lib" >&2
    exit 1
fi
# A failed installer may have removed an empty library directory while this
# invocation was opening it. Only use the lock if the path still names it.
[ . -ef "$lib" ] || refuse_path "$lib"
CDPATH= cd -P -- "$original_dir" || exit 1

cleanup() {
    # If the runtime rename completed before a signal, the pair is published.
    committed=false
    if "$publishing_runtime" && ! path_exists "$staged"; then committed=true; fi
    if ! "$committed" && "$publishing_launcher" && ! path_exists "$link_stage/vork" && launcher_matches; then
        rm -f "$launcher" || true
    fi
    if [ -n "$retired" ]; then
        if "$committed"; then
            if ! save_retirement; then
                echo "The previous installation is preserved at $retired/vork." >&2
            fi
        elif owns_retirement && vork_tree "$retired/vork"; then
            if publish_runtime "$retired/vork"; then
                clear_retirement_slot || true
            else
                echo "Could not restore the previous install; it is preserved at $retired/vork" >&2
            fi
        elif owns_retirement && ! path_exists "$retired/vork"; then
            clear_retirement_slot || true
        fi
    fi
    if [ -n "$stage" ] && ! rmdir "$stage" 2>/dev/null; then
        echo "Unpublished vork staging tree kept at $stage." >&2
    fi
    if [ -n "$link_stage" ]; then
        if [ -L "$link_stage/vork" ]; then rm -f "$link_stage/vork" || true; fi
        rmdir "$link_stage" 2>/dev/null || true
    fi
    if [ -n "$work" ]; then rm -rf "$work" || true; fi
    # On pre-publication failure, remove only empty directories created for
    # locking. Keep the lock held until this cleanup is done.
    directory=$lib
    while [ "$directory" != "$lib_ancestor" ]; do
        rmdir "$directory" 2>/dev/null || break
        directory=${directory%/*}
        directory=${directory:-/}
    done
}
trap cleanup EXIT
trap 'exit 130' HUP INT TERM
check_destinations
recover_install
work=$(mktemp -d)
fetch() {
    curl -fL --connect-timeout 30 --max-time 5400 --speed-limit 1024 --speed-time 120 --retry 3 "$base/$1" -o "$work/$1" || {
        echo "Could not download $base/$1" >&2
        echo "Nothing was installed. Check free space in $work, your connection (each attempt stops after 90 minutes or 120 seconds below 1 KiB/s), and that vork $version has this file: https://github.com/$repo/releases" >&2
        exit 1
    }
}
if [ -n "$bundled" ]; then
    archive=$bundled
    echo "Using bundled archive: $installer_dir/$archive"
    [ -f "$installer_dir/SHA256SUMS" ] || { echo 'Bundled archive requires SHA256SUMS beside install.sh' >&2; exit 1; }
    cp "$installer_dir/$archive" "$work/$archive"
    cp "$installer_dir/SHA256SUMS" "$work/SHA256SUMS"
else
    # The checksum list says which archives this release has; releases before 0.6.0 have no .tar.xz.
    fetch SHA256SUMS
    if [ -n "$unxz" ] && awk -v name="$compact" '$2 == name || $2 == "*" name {found = 1} END {exit !found}' "$work/SHA256SUMS"; then
        archive=$compact
    fi
    fetch "$archive"
fi
# Run as root, tar gives extracted files the owner recorded in the archive, which fails where that
# chown is denied (rootless containers and other user namespaces). Keep the installing user as owner.
# GNU tar, bsdtar and busybox take --no-same-owner; -o is the short form busybox builds without long
# options take. Try each on an empty archive (one zero block); a tar that takes neither extracts as before.
owner_flag=''
for flag in --no-same-owner -o; do
    if dd if=/dev/zero bs=1024 count=1 2>/dev/null | tar -x "$flag" -f - 2>/dev/null; then owner_flag=$flag; break; fi
done
# List or extract the verified archive ($1 is t or x; further arguments go to tar).
unpack() {
    mode=$1; shift
    # Only extraction takes the owner flag; bsdtar refuses -o when listing.
    if [ "$mode" = x ] && [ -n "$owner_flag" ]; then set -- "$owner_flag" "$@"; fi
    case "$archive" in
        *.tar.gz) tar "-${mode}zf" "$work/$archive" "$@" ;;
        *) if [ "$unxz" = xz ]; then xz -dc "$work/$archive" | tar "-${mode}f" - "$@"
           else tar "-${mode}Jf" "$work/$archive" "$@"; fi ;;
    esac
}
(
    cd "$work" || exit 1
    awk -v name="$archive" '$2 == name || $2 == "*" name {print}' SHA256SUMS > selected.sha256
    [ "$(wc -l < selected.sha256 | tr -d ' ')" = 1 ] || { echo "Missing or ambiguous checksum for $archive; nothing was installed." >&2; exit 1; }
    if command -v sha256sum >/dev/null 2>&1; then sha256sum -c selected.sha256 || exit 2
    else shasum -a 256 -c selected.sha256 || exit 2; fi
) || {
    status=$?
    if [ "$status" = 2 ]; then echo "Checksum mismatch for $archive: the download is damaged or altered. Nothing was installed; run this again." >&2; fi
    exit 1
}
# Refuse traversal paths before extracting a verified archive.
if unpack t | LC_ALL=C grep -E '(^/|(^|/)\.\.(/|$))' >/dev/null; then
    echo 'Unsafe archive path' >&2; exit 1
fi
# Stage on the runtime's filesystem so publication is a rename.
mkdir -p "$bin"
stage=$(mktemp -d "$lib/.vork-new.XXXXXX")
staged=$stage/vork
mkdir "$staged"
if ! unpack x -C "$staged" 2>"$work/extract.log"; then
    echo "Could not extract vork into $staged; the existing install was not changed. The extractor reported:" >&2
    head -n 8 "$work/extract.log" >&2
    echo "If that does not name the cause, it may be too little free space on $prefix (the expanded release must fit beside the existing install; the download also occupies $work) or no write permission there." >&2
    exit 1
fi
chmod 755 "$staged"
if "$staged/vork" --version >"$work/version.log" 2>&1; then :
else
    status=$?
    if [ "$status" = 126 ]; then
        echo "Cannot execute $staged/vork. Check executable permissions and whether $prefix is mounted noexec; choose an executable filesystem with PREFIX. The existing install was not changed." >&2
    else
        echo "This vork build could not start (exit $status); check the native error below for missing runtime libraries or platform incompatibility. The existing install was not changed." >&2
    fi
    cat "$work/version.log" >&2
    exit 1
fi
for reserved_manifest in .vork-installed vdb/.vork-installed usd/.vork-installed; do
    if path_exists "$staged/$reserved_manifest"; then echo 'Unsafe archive path' >&2; exit 1; fi
done
write_manifest "$staged" "$work/manifest" "$work/manifest-hashes" || exit 1
mv "$work/manifest" "$staged/.vork-installed"
# Publish the launcher first. Its target becomes live when the runtime rename
# succeeds. Cleanup removes a newly published link if that rename fails.
if path_exists "$launcher"; then
    launcher_matches || refuse_path "$launcher"
else
    link_stage=$(mktemp -d "$bin/.vork-link.XXXXXX")
    ln -s "$installed/vork" "$link_stage/vork"
    publishing_launcher=true
    mv -n "$link_stage/vork" "$bin/" && ! path_exists "$link_stage/vork" || refuse_path "$launcher"
fi
if path_exists "$installed"; then
    vork_tree "$installed" || refuse_path "$installed"
    mkdir "$stage/.vork-previous"
    printf 'vork\n' > "$stage/.vork-previous/owner"
    mv -n "$stage/.vork-previous" "$lib/"
    if path_exists "$stage/.vork-previous"; then refuse_retirement; fi
    retired=$pending
    mv "$installed" "$retired/vork"
fi
publishing_runtime=true
publish_runtime "$staged" || refuse_path "$installed"
if [ -n "$retired" ]; then
    if save_retirement; then
        retired=''
    else
        echo "The previous installation is preserved at $retired/vork." >&2
        retired=''
    fi
fi
"$launcher" --version

# Let new shells find vork. Custom prefixes require explicit opt-in.
quoted_exe=$(shell_quote "$prefix/bin/vork")
quoted_bin=$(shell_quote "$prefix/bin")
path_line="export PATH=$quoted_bin:\"\$PATH\""
path_note=''
if "$path_separator"; then
    path_note="Call vork directly: $quoted_exe"
elif ! "$modify_path"; then
    case ":$PATH:" in
        *":$prefix/bin:"*) ;;
        *) path_note="Add vork to PATH by putting this in your shell startup file:
  $path_line" ;;
    esac
else
    if [ -z "${PREFIX:-}" ]; then path_line='export PATH="$HOME/.local/bin:$PATH"'; fi
    case "${SHELL:-}" in
        # Every zsh reads .zshenv; .zshrc is interactive only.
        */zsh) rc_files="${ZDOTDIR:-$HOME}/.zshenv" ;;
        */bash)
            # Interactive shells read .bashrc. Login shells read only the first of these, and a stock
            # .bashrc returns early when not interactive, so the login file needs the line as well.
            if [ -e "$HOME/.bash_profile" ]; then login_rc="$HOME/.bash_profile"
            elif [ -e "$HOME/.bash_login" ]; then login_rc="$HOME/.bash_login"
            elif [ -e "$HOME/.profile" ] || [ "$(uname -s)" != Darwin ]; then login_rc="$HOME/.profile"
            else login_rc="$HOME/.bash_profile"; fi
            rc_files="$HOME/.bashrc
$login_rc" ;;
        */fish)
            rc_files="${XDG_CONFIG_HOME:-$HOME/.config}/fish/conf.d/vork.fish"
            if [ -n "${PREFIX:-}" ]; then path_line="fish_add_path -g $quoted_bin"
            else path_line='fish_add_path -g "$HOME/.local/bin"'; fi
            mkdir -p "$(dirname "$rc_files")" 2>/dev/null || true ;;
        *) rc_files="$HOME/.profile" ;;
    esac
    added=''
    failed=''
    while IFS= read -r rc; do
        if [ -f "$rc" ] && grep -Fqx "$path_line" "$rc"; then added="$added $rc"; continue; fi
        if printf '\n# Added by the vork installer\n%s\n' "$path_line" >> "$rc" 2>/dev/null; then added="$added $rc"
        else failed="$failed $rc"; fi
    done <<RC_FILES
$rc_files
RC_FILES
    if [ -n "$added" ]; then path_note="New shells that read$added find vork. In this shell, or one that reads none of those (such as plain \`bash -c\`), run:
  $path_line
or call it directly: $quoted_exe"; fi
    if [ -n "$failed" ]; then path_note="${path_note:+$path_note
}Could not write$failed. Put this in your shell startup file:
  $path_line"; fi
fi

if [ "${VORK_SKIP_SETUP:-}" = 1 ]; then
    echo 'Skipping vork setup (VORK_SKIP_SETUP=1); run `vork setup` before rendering.'
else
    echo 'Preparing shaders for this GPU; native progress reports the current phase...'
    VORK_DOWNLOAD_BASE="$base" "$launcher" setup || {
        echo "vork is installed at $prefix/bin/vork, but setup failed. Follow the report above, then run: $quoted_exe setup" >&2
        if [ -n "$path_note" ]; then printf '%s\n' "$path_note" >&2; fi
        exit 1
    }
fi
echo "Installed to $prefix/bin/vork."
if [ -n "$path_note" ]; then printf '%s\n' "$path_note"; fi
}
{ install_vork "$@"; }
