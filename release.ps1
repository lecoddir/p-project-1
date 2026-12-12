[CmdletBinding()]
param([switch]$Fake, [int]$Port = 8821, [string]$Python,[string]$TlsCert,[string]$TlsKey)
$ErrorActionPreference = 'Stop'
if (-not $Python) {
    $Python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'

}
if (-not (Test-Path -LiteralPath $Python)) { throw '기존 Python 환경의 경로를 -Python으로 지정하세요.' }
if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'frontend\dist\index.html'))) {
    throw '먼저 프런트엔드 프로덕션 빌드를 준비하세요.'
}
$arguments = @('-B','-X','utf8',(Join-Path $PSScriptRoot 'launch.py'),'--port',"$Port")
if ($TlsCert -and $TlsKey) { $arguments += @("--tls-cert",$TlsCert,"--tls-key",$TlsKey) }
if ($Fake) { $arguments += '--fake' }
& $Python @arguments
exit $LASTEXITCODE
