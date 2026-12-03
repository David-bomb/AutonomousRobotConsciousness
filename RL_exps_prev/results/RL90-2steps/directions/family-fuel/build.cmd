@echo off
setlocal
call "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
pushd "%~dp0"
cl /nologo /O2 /MT /EHsc /std:c++17 /LD family.cpp /link /out:fuel_fields.dll
set "code=%errorlevel%"
popd
exit /b %code%
