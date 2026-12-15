@echo off
setlocal
call "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
pushd "%~dp0"
cl /nologo /O2 /MT /EHsc /std:c++17 /LD frontier.cpp /link /out:frontier.dll
set "exitcode=%errorlevel%"
popd
exit /b %exitcode%
