# Retain the original PowerShell entry point for the web asset export.
$ErrorActionPreference = 'Stop'
& node (Join-Path $PSScriptRoot 'build_brand.cjs')
if ($LASTEXITCODE -ne 0) { throw 'APF brand export failed.' }
