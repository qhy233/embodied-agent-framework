#!/usr/bin/env bash
set -eo pipefail

script_dir="$(
  cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1
  pwd -P
)"

xos_setup="${TIENYI_XOS_SETUP:-${HOME}/xos/setup.bash}"
if [[ ! -r "${xos_setup}" ]]; then
  echo "错误：找不到 XOS 初始化脚本：${xos_setup}" >&2
  echo "可通过 TIENYI_XOS_SETUP 指定其路径。" >&2
  exit 1
fi
source "${xos_setup}"

venv_dir="${TIENYI_VENV_DIR:-}"
if [[ -n "${venv_dir}" ]]; then
  venv_dir="$(
    cd -- "${venv_dir}" >/dev/null 2>&1
    pwd -P
  )" || {
    echo "错误：TIENYI_VENV_DIR 指定的目录不存在。" >&2
    exit 1
  }
elif [[ -n "${VIRTUAL_ENV:-}" && -r "${VIRTUAL_ENV}/bin/activate" ]]; then
  venv_dir="${VIRTUAL_ENV}"
else
  for candidate in \
    "${script_dir}/.venv" \
    "${script_dir}/env" \
    "${script_dir}/../env"
  do
    if [[ -r "${candidate}/bin/activate" ]]; then
      venv_dir="$(
        cd -- "${candidate}" >/dev/null 2>&1
        pwd -P
      )"
      break
    fi
  done
fi

if [[ -z "${venv_dir}" || ! -r "${venv_dir}/bin/activate" ]]; then
  echo "错误：未找到 Python 虚拟环境。" >&2
  echo "请先激活环境，或通过 TIENYI_VENV_DIR 指定环境目录。" >&2
  exit 1
fi

if [[ "${VIRTUAL_ENV:-}" != "${venv_dir}" ]]; then
  source "${venv_dir}/bin/activate"
fi

# setup.bash references optional variables, so enable nounset only afterwards.
set -u

cd "${script_dir}"

export PYTHONUNBUFFERED=1

advertise_host="${TIENYI_WEB_ADVERTISE_HOST:-}"
if [[ -z "${advertise_host}" ]]; then
  if ! command -v ip >/dev/null 2>&1; then
    echo "错误：找不到 ip 命令，无法自动检测 WLAN 地址。" >&2
    exit 1
  fi

  advertise_host="$(
    ip -4 -o addr show up scope global |
      awk '
        !found && $2 ~ /^(wlan|wl)/ && $4 ~ /^172\./ {
          split($4, address, "/")
          print address[1]
          found = 1
        }
      '
  )"

  if [[ -z "${advertise_host}" ]]; then
    echo "错误：未找到 WLAN 接口上的 172.* IPv4 地址。" >&2
    echo "请检查无线网络，或通过 TIENYI_WEB_ADVERTISE_HOST 手动指定。" >&2
    exit 1
  fi
fi

echo "Web 访问地址使用 WLAN IPv4：${advertise_host}"

exec uv run --active --no-project python3 tienyi2_pro_web.py \
  --host "${TIENYI_WEB_BIND_HOST:-0.0.0.0}" \
  --port "${TIENYI_WEB_PORT:-8010}" \
  --advertise-host "${advertise_host}"
