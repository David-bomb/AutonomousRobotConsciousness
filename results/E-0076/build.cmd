@echo off
setlocal
call "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cl /nologo /std:c++17 /EHsc /O2 /MD /LD "%~dp0prefix76.cpp" /Fo"%~dp0prefix76.obj" /link /OUT:"%~dp0prefix76.dll" /IMPLIB:"%~dp0prefix76.lib"
exit /b %errorlevel%
