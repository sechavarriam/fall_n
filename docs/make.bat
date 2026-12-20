@ECHO OFF
REM SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
REM SPDX-License-Identifier: MPL-2.0

REM Documentation build helper for fall_n (Windows).
REM
REM   docs\make.bat html     - Doxygen XML + Sphinx HTML
REM   docs\make.bat clean    - remove generated output

pushd %~dp0

if "%SPHINXBUILD%" == "" set SPHINXBUILD=sphinx-build
set SOURCEDIR=.
set BUILDDIR=_build

if "%1" == "" goto html
if "%1" == "clean" goto clean

:html
where doxygen >NUL 2>NUL
if errorlevel 1 (
  echo [fall_n docs] doxygen not found; API reference pages will be empty.
) else (
  doxygen Doxyfile
)
%SPHINXBUILD% -b html %SOURCEDIR% %BUILDDIR%\html %SPHINXOPTS%
if errorlevel 1 goto end
echo.
echo Build finished. Open %BUILDDIR%\html\index.html
goto end

:clean
if exist %BUILDDIR% rmdir /S /Q %BUILDDIR%
if exist _doxygen rmdir /S /Q _doxygen
echo Cleaned.
goto end

:end
popd
