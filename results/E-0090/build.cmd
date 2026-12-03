@echo off
setlocal
call "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cl /nologo /std:c++17 /EHsc /O2 /MD /LD "%~dp0admit.cpp" /Fo"%~dp0runs\admit.obj" /link /OUT:"%~dp0admit.dll" /IMPLIB:"%~dp0runs\admit.lib"
exit /b %errorlevel%
