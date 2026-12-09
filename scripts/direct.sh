#!/usr/bin/env bash
# Execute a download directly over the host network.
set -eu
unset http_proxy https_proxy all_proxy ftp_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY FTP_PROXY
export no_proxy='*' NO_PROXY='*'
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=http.proxy GIT_CONFIG_VALUE_0=''
exec "$@"
