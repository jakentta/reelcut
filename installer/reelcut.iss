; Inno Setup recipe for the Reelcut installer.
; Built by build.ps1, which passes /DAppVersion=x.y.z
#define AppName "Reelcut"
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
AppId={{0809509C-480F-4F0A-8803-4375263C8D90}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppName}
AppPublisherURL=https://github.com/jakentta/reelcut
AppSupportURL=https://github.com/jakentta/reelcut
AppUpdatesURL=https://github.com/jakentta/reelcut/releases
VersionInfoVersion={#AppVersion}
VersionInfoDescription={#AppName} installer
VersionInfoProductName={#AppName}
VersionInfoProductVersion={#AppVersion}
VersionInfoCompany={#AppName}
; Installs for the current user only: no administrator rights needed.
PrivilegesRequired=lowest
DefaultDirName={autopf}\{#AppName}
DisableDirPage=yes
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
DisableReadyPage=yes
OutputDir=..\dist
OutputBaseFilename={#AppName}-Setup-{#AppVersion}
SetupIconFile=..\reelcut\reelcut.ico
UninstallDisplayIcon={app}\{#AppName}.exe
UninstallDisplayName={#AppName}
; The AI engine's graphics-card libraries are most of the size; one compressed block per thread.
Compression=lzma2/max
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=6
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
; Closes Reelcut and its AI engine if they are running, so their files can be replaced.
CloseApplications=force
RestartApplications=no

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[InstallDelete]
; remove the previous version's program files first, so old and new never mix
Type: filesandordirs; Name: "{app}\_internal"
Type: filesandordirs; Name: "{app}\runtime"

[UninstallDelete]
; downloaded updates and the backup of the version before (see reelcut/update.py)
Type: filesandordirs; Name: "{%USERPROFILE}\.reelcut\updates"

[Files]
Source: "..\dist\{#AppName}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppName}.exe"
Name: "{group}\Read me"; Filename: "{app}\README.txt"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppName}.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppName}.exe"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

; The AI model, stills, answers and preview copies in %USERPROFILE%\.reelcut are kept on
; uninstalling (see README.txt), so installing again needs no new download.
