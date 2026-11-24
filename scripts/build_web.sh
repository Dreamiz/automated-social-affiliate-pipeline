#!/usr/bin/env bash
set -o errexit
set -o nounset
set -o pipefail

pip install -r requirements-web.txt
python manage.py collectstatic --no-input
python manage.py migrate --noinput
python manage.py bootstrap_dashboard_roles
python manage.py bootstrap_operational_schema
