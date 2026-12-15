$ErrorActionPreference = 'Stop'
$source = (Resolve-Path (Join-Path $PSScriptRoot 'release')).Path
$destination = 'C:\Users\David\University\Diplom\results\RL90-2steps\capacity-filter\paired-history'
$files = @(Get-ChildItem -LiteralPath $source -File -Recurse)
if ($files.Count -lt 30 -or !(Test-Path -LiteralPath (Join-Path $source 'complete.zip'))) { throw 'Incomplete release' }
[void](New-Item -ItemType Directory -Force -Path $destination)
foreach ($file in $files) {
    $relative = [IO.Path]::GetRelativePath($source, $file.FullName)
    $target = [IO.Path]::GetFullPath((Join-Path $destination $relative))
    if (!$target.StartsWith($destination + '\',[StringComparison]::OrdinalIgnoreCase)) { throw 'Destination outside publication folder' }
    [void](New-Item -ItemType Directory -Force -Path ([IO.Path]::GetDirectoryName($target)))
    if (!(Test-Path -LiteralPath $target)) { [IO.File]::Copy($file.FullName,$target,$false) }
    if ((Get-FileHash -LiteralPath $target).Hash -ne (Get-FileHash -LiteralPath $file.FullName).Hash) { throw "Publication conflict at $target" }
}
Write-Output "$($files.Count) publication files verified."

