#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
image="${SUPERMIMIC_IMAGE:-isaaclab-base:local}"
python_bin="${SUPERMIMIC_PYTHON:-/opt/isaaclab-venv/bin/python}"
docker_cmd=(docker)
if ! docker info >/dev/null 2>&1; then docker_cmd=(sudo docker); fi
"${docker_cmd[@]}" image inspect "$image" >/dev/null

args=("$@")
headless=false
for ((i=0; i<${#args[@]}; i++)); do
    case "${args[i]}" in
        --headless) headless=true ;;
        --checkpoint|--motion)
            ((i+1<${#args[@]})) || { echo "Missing value for ${args[i]}" >&2; exit 2; }
            j=$((i+1))
            [[ "${args[j]}" != /workspace/* ]] || continue
            absolute="$(realpath -m -- "${args[j]}")"
            case "$absolute" in
                "$repo_dir"/*) args[j]="/workspace/${absolute#"$repo_dir"/}" ;;
                *) echo 'Paths must be inside RL_Learning.' >&2; exit 2 ;;
            esac ;;
    esac
done

viewer_uid="${SUDO_UID:-$(id -u)}"
viewer_gid="${SUDO_GID:-$(id -g)}"
viewer_home="$(getent passwd "$viewer_uid" | cut -d: -f6)"
cache="${VIDEO_MIMIC_VIEW_CACHE:-$viewer_home/.cache/go2-video-mimic/view}"
if [[ "$headless" == false && -z "${DISPLAY:-}" ]]; then
    echo 'No DISPLAY. Run play from a desktop terminal, or use --headless --steps N.' >&2
    exit 1
fi
if [[ "$(id -u)" == 0 ]]; then
    install -d -m 755 -o "$viewer_uid" -g "$viewer_gid" "$cache" "$cache/home" "$cache/warp"
else
    mkdir -p "$cache/home" "$cache/warp"
fi
extra=()
if [[ "$headless" == true ]]; then
    extra+=(--env MUJOCO_GL=egl --env PYOPENGL_PLATFORM=egl)
else
    command -v xauth >/dev/null || { echo 'Window playback requires host xauth.' >&2; exit 1; }
    if [[ -z "${XAUTHORITY:-}" ]]; then
        for authority in "/run/user/$viewer_uid/gdm/Xauthority" "$viewer_home/.Xauthority"; do
            if [[ -r "$authority" ]]; then export XAUTHORITY="$authority"; break; fi
        done
    fi
    cookie="$(mktemp "$cache/xauth.XXXXXX")"
    trap 'rm -f -- "$cookie"' EXIT
    xauth nlist "$DISPLAY" | sed 's/^..../ffff/' | xauth -f "$cookie" nmerge -
    [[ -s "$cookie" ]] || { echo 'No X11 authentication cookie for DISPLAY.' >&2; exit 1; }
    chmod 644 "$cookie"
    extra+=(--env MUJOCO_GL=glfw --env PYGLFW_LIBRARY_VARIANT=x11
            --env "DISPLAY=$DISPLAY" --env XAUTHORITY=/tmp/video-mimic.xauth
            --mount 'type=bind,source=/tmp/.X11-unix,target=/tmp/.X11-unix,readonly'
            --mount "type=bind,source=$cookie,target=/tmp/video-mimic.xauth,readonly")
fi
"${docker_cmd[@]}" run --rm --init --pull=never --network none --gpus all --shm-size=2g \
    --user "$viewer_uid:$viewer_gid" --workdir /workspace --entrypoint "$python_bin" \
    --env PYTHONPATH=/workspace/projects --env PYTHONDONTWRITEBYTECODE=1 --env PYTHONUNBUFFERED=1 \
    --env TZ=Asia/Shanghai --env HOME=/cache/home --env XDG_CACHE_HOME=/cache \
    --env WARP_CACHE_PATH=/cache/warp --env OPENBLAS_NUM_THREADS=1 \
    --env NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display \
    --mount "type=bind,source=$repo_dir,target=/workspace,readonly" \
    --mount "type=bind,source=$cache,target=/cache" \
    "${extra[@]}" "$image" -m go2_video_mimic.view "${args[@]}"
