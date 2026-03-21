#!/usr/bin/env bash
set -euo pipefail

DB_NAME="${DB_NAME:-db_tourist_recommend}"
DB_USER="${DB_USER:-recsys_user}"
DB_PASSWORD="${DB_PASSWORD:-recsys_pass_123}"
IMPORT_SQL_PATH="${IMPORT_SQL_PATH:-}"

assert_safe_identifier() {
  local value="$1"
  local field="$2"
  if [[ ! "$value" =~ ^[A-Za-z0-9_]+$ ]]; then
    echo "Error: ${field} contains unsafe characters. Allowed: letters, digits, underscore."
    exit 1
  fi
}

escape_sql_literal() {
  printf "%s" "$1" | sed "s/'/''/g"
}

echo "[1/6] Checking mysql client..."
if ! command -v mysql >/dev/null 2>&1; then
  echo "MySQL not found, trying to install..."
  if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y mysql-server
  elif command -v dnf >/dev/null 2>&1; then
    sudo dnf install -y mysql-server
  elif command -v yum >/dev/null 2>&1; then
    sudo yum install -y mysql-server
  else
    echo "Unsupported package manager. Please install MySQL manually."
    exit 1
  fi
fi

echo "[2/6] Ensuring MySQL service is running..."
if command -v systemctl >/dev/null 2>&1; then
  sudo systemctl enable --now mysql || sudo systemctl enable --now mysqld || true
fi

echo "[3/6] Creating database/user..."
assert_safe_identifier "${DB_NAME}" "DB_NAME"
assert_safe_identifier "${DB_USER}" "DB_USER"

DB_NAME_ESC="$(escape_sql_literal "${DB_NAME}")"
DB_USER_ESC="$(escape_sql_literal "${DB_USER}")"
DB_PASSWORD_ESC="$(escape_sql_literal "${DB_PASSWORD}")"

sudo mysql <<SQL
CREATE DATABASE IF NOT EXISTS ${DB_NAME_ESC} DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci;
CREATE USER IF NOT EXISTS '${DB_USER_ESC}'@'%' IDENTIFIED BY '${DB_PASSWORD_ESC}';
GRANT ALL PRIVILEGES ON ${DB_NAME_ESC}.* TO '${DB_USER_ESC}'@'%';
FLUSH PRIVILEGES;
SQL

echo "[4/6] Optional SQL import..."
if [[ -n "${IMPORT_SQL_PATH}" && -f "${IMPORT_SQL_PATH}" ]]; then
  sudo mysql "${DB_NAME}" < "${IMPORT_SQL_PATH}"
  echo "Imported SQL: ${IMPORT_SQL_PATH}"
else
  echo "No SQL import path provided, skip."
fi

echo "[5/6] Verify connection..."
mysql -u "${DB_USER}" -p"${DB_PASSWORD}" -e "SHOW DATABASES LIKE '${DB_NAME}';"

echo "[6/6] Done."
echo "Please update .env with RECSYS_DB_* values."
