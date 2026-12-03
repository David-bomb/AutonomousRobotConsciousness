@echo off
setlocal
if not defined DIPLOM_ROOT set "DIPLOM_ROOT=C:\Users\David\University\Diplom"
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
pushd "%~dp0"
cl /nologo /O2 /EHsc /std:c++17 /LD /I"%DIPLOM_ROOT%\results\RL90-2steps\survey" conditioned.cpp /link /OUT:conditioned.dll
set rc=%errorlevel%
popd
exit /b %rc%
