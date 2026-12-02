; Inno Setup recipe for Panchromium-<version>-Setup.exe.
; build.ps1 runs it after PyInstaller has made dist\Panchromium, passing the version:
;   ISCC.exe /DAppVersion=0.1.0 installer.iss
;
; The installer copies dist\Panchromium into the user's own Programs folder (no admin rights
; needed; it can also install for all users if they choose), adds Start-menu and optional
; desktop shortcuts, can make .cif and .pchr files open in Panchromium, and adds an uninstaller.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
; AppId identifies Panchromium to Windows for updates and uninstalling. NEVER change it.
AppId={{7C3E5B9A-4F21-4D8E-9A6B-2E1F0C5D8A37}
AppName=Panchromium
AppVersion={#AppVersion}
AppVerName=Panchromium {#AppVersion}
AppPublisher=Eduardo Carrillo-Aravena
DefaultDirName={autopf}\Panchromium
DefaultGroupName=Panchromium
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
LicenseFile=..\LICENSE
SetupIconFile=..\panchromium\assets\panchromium.ico
UninstallDisplayIcon={app}\Panchromium.exe
OutputDir=dist
OutputBaseFilename=Panchromium-{#AppVersion}-Setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ChangesAssociations=yes

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Shortcuts:"; Flags: unchecked
Name: "assoc"; Description: "Open .cif and .pchr files with Panchromium"; GroupDescription: "Files:"

[Files]
Source: "dist\Panchromium\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Panchromium"; Filename: "{app}\Panchromium.exe"
Name: "{group}\Uninstall Panchromium"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Panchromium"; Filename: "{app}\Panchromium.exe"; Tasks: desktopicon

[Registry]
; "Open with Panchromium" for .cif and .pchr. HKA = the current user's settings, or all users'
; when installed for everyone. Removed again on uninstall (uninsdeletekey / uninsdeletevalue).
Root: HKA; Subkey: "Software\Classes\Panchromium.File"; ValueType: string; ValueData: "Crystal structure"; Flags: uninsdeletekey; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\Panchromium.File\DefaultIcon"; ValueType: string; ValueData: "{app}\Panchromium.exe,0"; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\Panchromium.File\shell\open\command"; ValueType: string; ValueData: """{app}\Panchromium.exe"" ""%1"""; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\.cif\OpenWithProgids"; ValueType: string; ValueName: "Panchromium.File"; ValueData: ""; Flags: uninsdeletevalue; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\.pchr"; ValueType: string; ValueData: "Panchromium.File"; Flags: uninsdeletevalue; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\.pchr\OpenWithProgids"; ValueType: string; ValueName: "Panchromium.File"; ValueData: ""; Flags: uninsdeletevalue; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\Applications\Panchromium.exe\SupportedTypes"; ValueType: string; ValueName: ".cif"; ValueData: ""; Flags: uninsdeletekey; Tasks: assoc

[Run]
Filename: "{app}\Panchromium.exe"; Description: "Start Panchromium now"; Flags: nowait postinstall skipifsilent
