# Script para subir COES_Peru a GitHub (solo contenido util, respeta .gitignore)
# Ejecutar desde esta carpeta (COES_Peru) en PowerShell:
#   .\subir_github.ps1
# El token se lee de la variable de entorno GITHUB_TOKEN (no lo pongas en el script)

param(
    [string]$Token = $env:GITHUB_TOKEN
)

if (-not $Token) {
    Write-Host "Uso: `$env:GITHUB_TOKEN = 'tu_token'; .\subir_github.ps1" -ForegroundColor Yellow
    Write-Host "O: .\subir_github.ps1 -Token 'ghp_...'" -ForegroundColor Yellow
    exit 1
}

$ErrorActionPreference = "Stop"
$repoUrl = "https://${Token}@github.com/andresriosinfo/COES-per-.git"

if (-not (Test-Path .git)) {
    git init
    git branch -M main
}
git remote remove origin 2>$null
git remote add origin $repoUrl
git add .
git status
git commit -m "Modelo dinamico prediccion maxima demanda COES Peru (julio 2025)" --allow-empty 2>$null
git push -u origin main --force
Write-Host "Listo. Revoca el token en GitHub si lo usaste solo para esto." -ForegroundColor Green
