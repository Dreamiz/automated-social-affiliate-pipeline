#!/usr/bin/env bash
set -o errexit
set -o nounset
set -o pipefail

pip install -r requirements-web.txt
python manage.py collectstatic --no-input
python manage.py migrate --noinput
python manage.py bootstrap_dashboard_roles
python manage.py bootstrap_operational_schema

# Optional first-run accounts. Keep credentials only in Render environment
# variables, never in this repository. Existing users keep their password unless
# the management command is invoked explicitly with --reset-password.
provision_dashboard_account() {
  local role="$1"
  local username_variable="$2"
  local password_variable="$3"
  local username="${!username_variable:-}"
  local password="${!password_variable:-}"

  if [[ -z "$username" && -z "$password" ]]; then
    return
  fi

  if [[ -z "$username" || -z "$password" ]]; then
    echo "Both ${username_variable} and ${password_variable} must be configured together." >&2
    exit 1
  fi

  local reset_args=()
  if [[ "${DASHBOARD_RESET_PASSWORDS:-0}" == "1" ]]; then
    reset_args+=(--reset-password)
  fi
  DASHBOARD_USER_PASSWORD="$password" \
    python manage.py provision_dashboard_user --username "$username" --role "$role" "${reset_args[@]}"
}

provision_dashboard_account admin DASHBOARD_ADMIN_USERNAME DASHBOARD_ADMIN_PASSWORD
provision_dashboard_account analyst DASHBOARD_ANALYST_USERNAME DASHBOARD_ANALYST_PASSWORD
provision_dashboard_account viewer DASHBOARD_VIEWER_USERNAME DASHBOARD_VIEWER_PASSWORD
