#!/bin/sh
set -eu

python manage.py migrate --noinput
python manage.py bootstrap_operational_schema
exec "$@"
