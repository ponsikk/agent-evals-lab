$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$command = Get-Command uv.exe -ErrorAction SilentlyContinue
if ($command) {
    $runner = $command.Source
} else {
    $cache = Join-Path $env:LOCALAPPDATA 'AgentEvalsLab\uv-0.11.0'
    $runner = Join-Path $cache 'uv.exe'
    if (!(Test-Path $runner)) {
        $scratch = New-Item -Path (Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid())) -ItemType Directory
        try {
            $zip = Join-Path $scratch.FullName 'uv.zip'
            Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/astral-sh/uv/releases/download/0.11.0/uv-x86_64-pc-windows-msvc.zip' -OutFile $zip
            if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne 'e21d00b172df83531564a95e75a2bdc0c59b471dbb3515f0c1b4d6ef657dc451') { throw 'uv checksum mismatch' }
            Expand-Archive -LiteralPath $zip -DestinationPath (Join-Path $scratch.FullName 'files')
            $binary = Get-ChildItem (Join-Path $scratch.FullName 'files') -Recurse -Filter uv.exe | Select-Object -First 1
            New-Item $cache -ItemType Directory -Force | Out-Null
            Copy-Item $binary.FullName $runner
        } finally { Remove-Item -LiteralPath $scratch.FullName -Recurse -Force }
    }
}
& $runner run --locked --only-group desktop python desktop/windows.py
exit $LASTEXITCODE
