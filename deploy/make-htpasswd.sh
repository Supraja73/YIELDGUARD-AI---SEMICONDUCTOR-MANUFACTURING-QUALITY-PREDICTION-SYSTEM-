#!/bin/sh
# Create deploy/htpasswd for nginx basic auth. Usage: ./deploy/make-htpasswd.sh <username>
# The password is read from the terminal (not echoed) and never written anywhere except as an Apache-MD5 hash.
set -eu
user="${1:?usage: make-htpasswd.sh <username>}"
dir="$(cd "$(dirname "$0")" && pwd)"
printf 'Password for %s: ' "$user"; stty -echo 2>/dev/null || true; read -r pw; stty echo 2>/dev/null || true; printf '\n'
[ "${#pw}" -ge 12 ] || { echo "Use at least 12 characters." >&2; exit 1; }
hash="$(printf '%s' "$pw" | openssl passwd -apr1 -stdin)"
umask 077
printf '%s:%s\n' "$user" "$hash" > "$dir/htpasswd"
echo "Wrote $dir/htpasswd"
