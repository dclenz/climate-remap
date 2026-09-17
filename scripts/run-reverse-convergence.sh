#!/usr/bin/env bash

set -euo pipefail

usage() {
    printf 'Usage: %s [output-directory] [N or NxNxN ...]\n' "$0" >&2
}

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
project_root="$(cd -- "${script_dir}/.." && pwd -P)"
output_root="${1:-${project_root}/runs/reverse-convergence-niskine-reg1}"
if [[ $# -gt 0 ]]; then
    shift
fi
configurations=("$@")
if [[ ${#configurations[@]} -eq 0 ]]; then
    configurations=(7 11 17 25 35 45)
fi

normalize_configuration() {
    local configuration="$1"
    if [[ "${configuration}" =~ ^([0-9]+)$ ]]; then
        printf '%s %s %s\n' "${BASH_REMATCH[1]}" "${BASH_REMATCH[1]}" "${BASH_REMATCH[1]}"
    elif [[ "${configuration}" =~ ^([0-9]+)x([0-9]+)x([0-9]+)$ ]]; then
        printf '%s %s %s\n' "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}" "${BASH_REMATCH[3]}"
    else
        return 1
    fi
}

if [[ -z "${MFA_REMAP_PATH:-}" ||
      ! -x "${MFA_REMAP_PATH}/bin/remap_loop" ||
      ! -x "${MFA_REMAP_PATH}/bin/compare_roundtrip" ]]; then
    printf 'Activate and rebuild the managed environment first:\n' >&2
    printf '  source %s/load-env.sh && spack install\n' "${project_root}" >&2
    exit 1
fi

mpas_file="${REVERSE_MPAS_FILE:-${project_root}/data/mpas_grid_tstep0.h5m}"
roms_file="${REVERSE_ROMS_FILE:-${project_root}/data/roms_3d_projected_niskine.h5m}"
forward_controls="${REVERSE_FORWARD_CONTROLS:-25x25x31}"
forward_regularization="${FORWARD_REGULARIZATION:-1}"
reverse_regularization="${REVERSE_REGULARIZATION:-1}"
degree="${REVERSE_DEGREE:-2}"
threads="${MFA_NUM_THREADS:-unlimited}"

if ! normalized_forward="$(normalize_configuration "${forward_controls}")"; then
    printf 'REVERSE_FORWARD_CONTROLS must be N or NxNxN; received: %s\n' \
        "${forward_controls}" >&2
    exit 2
fi
read -r forward_x forward_y forward_z <<< "${normalized_forward}"

for value_name in FORWARD_REGULARIZATION REVERSE_REGULARIZATION; do
    if [[ "${value_name}" == FORWARD_REGULARIZATION ]]; then
        value="${forward_regularization}"
    else
        value="${reverse_regularization}"
    fi
    if ! awk -v candidate="${value}" \
        'BEGIN { exit !(candidate ~ /^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$/ && candidate > 0) }'
    then
        printf '%s must be a positive number; received: %s\n' "${value_name}" "${value}" >&2
        exit 2
    fi
done
if ! [[ "${degree}" =~ ^[0-9]+$ ]] || (( degree < 1 )); then
    printf 'REVERSE_DEGREE must be a positive integer; received: %s\n' "${degree}" >&2
    exit 2
fi
for configuration in "${configurations[@]}"; do
    if ! normalized="$(normalize_configuration "${configuration}")"; then
        printf 'Controls must be N or NxNxN; received: %s\n' "${configuration}" >&2
        usage
        exit 2
    fi
    read -r nx ny nz <<< "${normalized}"
    if (( nx <= degree || ny <= degree || nz <= degree )); then
        printf 'Each control count must exceed degree %s; received: %s\n' \
            "${degree}" "${configuration}" >&2
        exit 2
    fi
done
for required_file in "${mpas_file}" "${roms_file}"; do
    if [[ ! -f "${required_file}" ]]; then
        printf 'Required input is missing: %s\n' "${required_file}" >&2
        exit 1
    fi
done
mkdir -p "${output_root}"
output_root="$(cd -- "${output_root}" && pwd -P)"

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

revision="$(git -C "${project_root}" rev-parse HEAD)"
branch="$(git -C "${project_root}" branch --show-current)"
dirty=false
if [[ -n "$(git -C "${project_root}" status --porcelain --untracked-files=normal)" ]]; then
    dirty=true
fi
executable="${MFA_REMAP_PATH}/bin/remap_loop"
mpas_sha256="$(sha256_file "${mpas_file}")"
roms_sha256="$(sha256_file "${roms_file}")"
executable_sha256="$(sha256_file "${executable}")"
compare_sha256="$(sha256_file "${MFA_REMAP_PATH}/bin/compare_roundtrip")"

normalized_configurations=()
for configuration in "${configurations[@]}"; do
    normalized="$(normalize_configuration "${configuration}")"
    read -r nx ny nz <<< "${normalized}"
    label="${nx}x${ny}x${nz}"
    normalized_configurations+=("${label}")
    run_dir="${output_root}/nctrl-${label}"
    if [[ -e "${run_dir}" && -n "$(find "${run_dir}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
        printf 'Refusing to overwrite non-empty run directory: %s\n' "${run_dir}" >&2
        exit 1
    fi
    mkdir -p "${run_dir}"
    manifest="${run_dir}/run-manifest.txt"
    log="${run_dir}/run.log"
    {
        printf 'manifest_version=1\n'
        printf 'study=reverse_fidelity_convergence\n'
        printf 'status=running\n'
        printf 'started_utc=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
        printf 'git_revision=%s\n' "${revision}"
        printf 'git_branch=%s\n' "${branch}"
        printf 'git_dirty=%s\n' "${dirty}"
        printf 'executable=%s\n' "${executable}"
        printf 'executable_sha256=%s\n' "${executable_sha256}"
        printf 'compare_executable_sha256=%s\n' "${compare_sha256}"
        printf 'mpas_file=%s\n' "${mpas_file}"
        printf 'mpas_sha256=%s\n' "${mpas_sha256}"
        printf 'roms_file=%s\n' "${roms_file}"
        printf 'roms_sha256=%s\n' "${roms_sha256}"
        printf 'forward_degree=%s\n' "${degree}"
        printf 'forward_controls=%s,%s,%s\n' "${forward_x}" "${forward_y}" "${forward_z}"
        printf 'forward_regularization=%s\n' "${forward_regularization}"
        printf 'forward_regularize_first_and_second=0\n'
        printf 'reverse_degree=%s\n' "${degree}"
        printf 'reverse_controls=%s,%s,%s\n' "${nx}" "${ny}" "${nz}"
        printf 'reverse_control_sites=%s\n' "$((nx * ny * nz))"
        printf 'reverse_regularization=%s\n' "${reverse_regularization}"
        printf 'reverse_regularize_first_and_second=0\n'
        printf 'mfa_num_threads=%s\n' "${threads}"
        printf 'command=%q --dom_dim 3 --vars_degree %q --vars_nctrl %q --vars_nctrl %q --vars_nctrl %q --reverse_vars_degree %q --reverse_vars_nctrl %q --reverse_vars_nctrl %q --reverse_vars_nctrl %q --regularization %q --reverse_regularization %q --reg1and2 0 --reverse_reg1and2 0 --varNames timeDaily_avg_activeTracers_temperature_3d --varNames timeDaily_avg_activeTracers_salinity_3d --mpasfile %q --romsfile %q --serialize_forward 0 --serialize_reverse 0\n' \
            "${executable}" "${degree}" "${forward_x}" "${forward_y}" "${forward_z}" \
            "${degree}" "${nx}" "${ny}" "${nz}" "${forward_regularization}" \
            "${reverse_regularization}" "${mpas_file}" "${roms_file}"
    } > "${manifest}"

    set +e
    (
        cd -- "${run_dir}"
        "${executable}" \
            --dom_dim 3 \
            --vars_degree "${degree}" \
            --vars_nctrl "${forward_x}" \
            --vars_nctrl "${forward_y}" \
            --vars_nctrl "${forward_z}" \
            --reverse_vars_degree "${degree}" \
            --reverse_vars_nctrl "${nx}" \
            --reverse_vars_nctrl "${ny}" \
            --reverse_vars_nctrl "${nz}" \
            --regularization "${forward_regularization}" \
            --reverse_regularization "${reverse_regularization}" \
            --reg1and2 0 \
            --reverse_reg1and2 0 \
            --varNames timeDaily_avg_activeTracers_temperature_3d \
            --varNames timeDaily_avg_activeTracers_salinity_3d \
            --mpasfile "${mpas_file}" \
            --romsfile "${roms_file}" \
            --serialize_forward 0 \
            --serialize_reverse 0
    ) 2>&1 | tee "${log}"
    status=${PIPESTATUS[0]}
    set -e
    {
        printf 'finished_utc=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
        printf 'exit_status=%s\n' "${status}"
        if [[ ${status} -eq 0 ]]; then
            printf 'status=complete\n'
        else
            printf 'status=failed\n'
        fi
        for name in forward_remap.h5m roundtrip_mpas.h5m \
                    source_reconstruction_metrics.csv roundtrip_metrics.csv \
                    error_decomposition_metrics.csv run.log; do
            path="${run_dir}/${name}"
            if [[ -f "${path}" ]]; then
                key="${name//[^[:alnum:]]/_}"
                printf '%s_bytes=%s\n' "${key}" "$(wc -c < "${path}" | tr -d ' ')"
                printf '%s_sha256=%s\n' "${key}" "$(sha256_file "${path}")"
            fi
        done
    } >> "${manifest}"
    if [[ ${status} -ne 0 ]]; then
        exit "${status}"
    fi
done

for ((index = 1; index < ${#normalized_configurations[@]}; index++)); do
    reference="${normalized_configurations[index - 1]}"
    candidate="${normalized_configurations[index]}"
    "${MFA_REMAP_PATH}/bin/compare_roundtrip" \
        "${output_root}/nctrl-${reference}/roundtrip_mpas.h5m" \
        "${output_root}/nctrl-${candidate}/roundtrip_mpas.h5m" \
        "${output_root}/compare-${reference}-to-${candidate}.csv"
done

largest="${normalized_configurations[${#normalized_configurations[@]} - 1]}"
for configuration in "${normalized_configurations[@]}"; do
    if [[ "${configuration}" == "${largest}" ]]; then
        continue
    fi
    "${MFA_REMAP_PATH}/bin/compare_roundtrip" \
        "${output_root}/nctrl-${largest}/roundtrip_mpas.h5m" \
        "${output_root}/nctrl-${configuration}/roundtrip_mpas.h5m" \
        "${output_root}/compare-${largest}-reference-to-${configuration}.csv"
done

"${script_dir}/summarize-reverse-convergence.py" "${output_root}"
printf 'Reverse convergence study complete: %s\n' "${output_root}"
