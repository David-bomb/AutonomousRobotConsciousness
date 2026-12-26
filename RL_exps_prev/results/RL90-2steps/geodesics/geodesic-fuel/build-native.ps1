$ErrorActionPreference='Stop'
$vs='C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Tools\MSVC'
$installed=Get-ChildItem -LiteralPath $vs -Directory | Sort-Object Name -Descending | Select-Object -First 1
$v=$installed.FullName
$sdk='C:\Program Files (x86)\Windows Kits\10'
$version=(Get-ChildItem -LiteralPath "$sdk\Include" -Directory | Sort-Object Name -Descending | Select-Object -First 1).Name
$env:INCLUDE="$v\include;$sdk\Include\$version\ucrt;$sdk\Include\$version\um;$sdk\Include\$version\shared"
$env:LIB="$v\lib\x64;$sdk\Lib\$version\ucrt\x64;$sdk\Lib\$version\um\x64"
$env:PATH="$v\bin\Hostx64\x64;$env:PATH"
& "$v\bin\Hostx64\x64\cl.exe" /nologo /O2 /EHsc /std:c++17 /LD "$PSScriptRoot\geodesics.cpp" "/Fo$PSScriptRoot\joint.obj" "/Fe$PSScriptRoot\joint.dll" /link "/IMPLIB:$PSScriptRoot\joint.lib"
exit $LASTEXITCODE
