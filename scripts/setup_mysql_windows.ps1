param(
  [string]$DbName = "db_tourist_recommend",
  [string]$DbUser = "recsys_user",
  [string]$DbPassword = "recsys_pass_123",
  [string]$RootUser = "root",
  [string]$RootPassword = "",
  [string]$ImportSqlPath = ""
)

$ErrorActionPreference = "Stop"

function Assert-SafeIdentifier([string]$Value, [string]$FieldName) {
  if ($Value -notmatch '^[A-Za-z0-9_]+$') {
    throw "$FieldName contains unsafe characters. Allowed: letters, digits, underscore."
  }
}

function Escape-SqlLiteral([string]$Value) {
  return $Value.Replace("'", "''")
}

function Test-CommandExists([string]$Name) {
  return $null -ne (Get-Command $Name -ErrorAction SilentlyContinue)
}

function Get-GitPathMySqlCandidate {
  $candidates = @(
    "C:\Program Files\MySQL\MySQL Server 8.0\bin\mysql.exe",
    "C:\Program Files\MySQL\MySQL Server 8.4\bin\mysql.exe",
    "C:\Program Files\MariaDB 11.0\bin\mysql.exe"
  )
  foreach ($c in $candidates) {
    if (Test-Path $c) { return $c }
  }
  return $null
}

Write-Host "[1/5] Checking MySQL client..."
$mysqlExe = $null
if (Test-CommandExists "mysql") {
  $mysqlExe = "mysql"
} else {
  $mysqlExe = Get-GitPathMySqlCandidate
}

if (-not $mysqlExe) {
  Write-Host "MySQL not found. Trying winget install..."
  if (-not (Test-CommandExists "winget")) {
    throw "winget not found. Please install MySQL manually first."
  }

  $pkgIds = @("Oracle.MySQL", "MySQL.MySQLServer")
  $installed = $false
  foreach ($id in $pkgIds) {
    try {
      winget install --id $id -e --source winget --accept-source-agreements --accept-package-agreements
      $installed = $true
      break
    } catch {
      Write-Host "Install attempt failed for package id: $id"
    }
  }
  if (-not $installed) {
    throw "MySQL auto-install failed. Please install manually from https://dev.mysql.com/downloads/installer/ ."
  }

  Start-Sleep -Seconds 3
  if (Test-CommandExists "mysql") {
    $mysqlExe = "mysql"
  } else {
    $mysqlExe = Get-GitPathMySqlCandidate
  }
}

if (-not $mysqlExe) {
  throw "mysql client still not found after installation."
}
Write-Host "Using mysql client: $mysqlExe"

Write-Host "[2/5] Ensuring MySQL service is running..."
$serviceNames = @("MySQL80", "MySQL", "mysql")
$serviceFound = $false
foreach ($svc in $serviceNames) {
  $s = Get-Service -Name $svc -ErrorAction SilentlyContinue
  if ($s) {
    $serviceFound = $true
    if ($s.Status -ne "Running") {
      Start-Service -Name $svc
      Write-Host "Started service: $svc"
    } else {
      Write-Host "Service already running: $svc"
    }
    break
  }
}
if (-not $serviceFound) {
  Write-Host "MySQL service not found in Windows services. Continuing with client checks."
}

Write-Host "[3/5] Creating database and user..."
Assert-SafeIdentifier -Value $DbName -FieldName "DbName"
Assert-SafeIdentifier -Value $DbUser -FieldName "DbUser"
Assert-SafeIdentifier -Value $RootUser -FieldName "RootUser"

$dbNameEsc = Escape-SqlLiteral $DbName
$dbUserEsc = Escape-SqlLiteral $DbUser
$dbPasswordEsc = Escape-SqlLiteral $DbPassword

$auth = @("-u", $RootUser)
if ($RootPassword -ne "") {
  $auth += @("-p$RootPassword")
}
$sqlCreate = @"
CREATE DATABASE IF NOT EXISTS $dbNameEsc DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci;
CREATE USER IF NOT EXISTS '$dbUserEsc'@'%' IDENTIFIED BY '$dbPasswordEsc';
GRANT ALL PRIVILEGES ON $dbNameEsc.* TO '$dbUserEsc'@'%';
FLUSH PRIVILEGES;
"@

& $mysqlExe @auth -e $sqlCreate

Write-Host "[4/5] Optional SQL import..."
if ($ImportSqlPath -ne "" -and (Test-Path $ImportSqlPath)) {
  $sqlContent = Get-Content $ImportSqlPath -Raw -Encoding UTF8
  $tempSql = New-TemporaryFile
  Set-Content -Path $tempSql -Value "USE $dbNameEsc;`n$sqlContent" -Encoding UTF8
  & $mysqlExe @auth $DbName "-e" (Get-Content -Raw $tempSql)
  Remove-Item $tempSql -Force
  Write-Host "Imported SQL: $ImportSqlPath"
} else {
  Write-Host "No SQL import path provided, skip."
}

Write-Host "[5/5] Done."
Write-Host "DB Name: $DbName"
Write-Host "DB User: $DbUser"
Write-Host "Tip: update .env with RECSYS_DB_* values."
