@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
pushd "%~dp0"
cl /nologo /O2 /std:c++17 /EHsc /LD messages.cpp /link /OUT:messages.dll
set result=%errorlevel%
popd
exit /b %result%
