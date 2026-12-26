$ErrorActionPreference = 'Stop'
$source = (Resolve-Path (Join-Path $PSScriptRoot 'release')).Path
$destination = 'C:\Users\David\University\Diplom\results\RL90-2steps\mandatory-descent\critical-fuel'
$files = @(Get-ChildItem -LiteralPath $source -File)
if ($files.Count -lt 120 -or !(Test-Path -LiteralPath (Join-Path $source 'complete.zip'))) { throw 'Incomplete release' }
[void](New-Item -ItemType Directory -Force -Path $destination)
foreach ($file in $files) {
    $target = [IO.Path]::GetFullPath((Join-Path $destination $file.Name))
    if ([IO.Path]::GetDirectoryName($target) -ne $destination) { throw 'Destination outside publication folder' }
    if (!(Test-Path -LiteralPath $target)) { [IO.File]::Copy($file.FullName,$target,$false) }
    if ((Get-FileHash -LiteralPath $target).Hash -ne (Get-FileHash -LiteralPath $file.FullName).Hash) { throw "Publication conflict at $target" }
}
Write-Output "$($files.Count) publication files verified."
