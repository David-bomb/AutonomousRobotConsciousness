@echo off
setlocal
call "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if not defined DIPLOM_ROOT set "DIPLOM_ROOT=C:\Users\David\University\Diplom"
pushd "%~dp0"
cl /nologo /O2 /MT /EHsc /std:c++17 /LD /I"%DIPLOM_ROOT%\results\RL90-2steps\transfer\topology\experiment" reference.cpp /link /out:reference.dll
set "code=%errorlevel%"
popd
exit /b %code%
