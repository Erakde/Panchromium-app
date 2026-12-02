# Installing Panchromium on Windows

You don't need Python or anything else. Panchromium comes with everything it needs.

**You need:** Windows 10 or 11 (64-bit) and about 1 GB of free disk space.
Blender is optional. You only need it to make final renders (see the end of this guide).

Download one of these from the **Releases** page of the Panchromium GitHub repository:

| File | Choose it if |
|---|---|
| `Panchromium-x.y.z-Setup.exe` (~120 MB) | you want a normal install with a Start-menu entry. **Recommended.** |
| `Panchromium-x.y.z-portable.zip` (~190 MB) | you can't install programs (no admin rights), or you want to run it from a USB stick |

## Option 1: Installer

1. Double-click `Panchromium-x.y.z-Setup.exe`.
2. If Windows says **"Windows protected your PC"**, click **More info**, then **Run anyway**.
   This happens because Panchromium isn't signed with a paid certificate. Windows doesn't
   recognise it yet, but that doesn't mean anything is wrong with it.
3. Choose to install **only for me** (no admin rights needed) or for all users.
4. Follow the steps. You can choose:
   - **Create a desktop shortcut**
   - **Open .cif and .pchr files with Panchromium**. This adds Panchromium to the
     *Open with* list for `.cif` files and makes it open `.pchr` pictures. It doesn't take
     `.cif` files away from other programs. To make Panchromium the default for `.cif`, right-click a
     `.cif` file → **Open with → Choose another app** → Panchromium → **Always**.
5. Start Panchromium from the Start menu.

**To update:** run the newer `Setup.exe`. It replaces the old version and keeps your settings.

**To uninstall:** Settings → Apps → Installed apps → Panchromium → Uninstall.

## Option 2: Portable

1. Right-click `Panchromium-x.y.z-portable.zip` → **Extract All…** and pick a folder
   (for example Documents, or a USB stick).
2. Open the extracted `Panchromium` folder and double-click **`Panchromium.exe`**.
   If Windows shows "Windows protected your PC", click **More info**, then **Run anyway**.
3. Optional: right-click `Panchromium.exe` → **Show more options** → **Pin to Start**, or
   **Send to → Desktop (create shortcut)**.

Keep all the files together. `Panchromium.exe` needs the `_internal` folder next to it.

**To remove it:** delete the folder. Panchromium also keeps a few settings (last folder, styles)
in the Windows registry under `HKEY_CURRENT_USER\Software\Panchromium`. You can leave them
there or delete them.

## Rendering with Blender (optional)

Panchromium shows and edits structures by itself. To make final, high-quality pictures it
uses [Blender](https://www.blender.org/download/), which is free (tested with Blender 5.0).

1. Install Blender with its normal installer.
2. In Panchromium, click **Render ▾** on the toolbar and choose **Render with Eevee** or **Render with Cycles**.
   The render settings are on the **Blender** tab. Panchromium finds Blender by itself. If it doesn't,
   click **Choose Blender…** on that tab and pick `blender.exe`
   (usually in `C:\Program Files\Blender Foundation\Blender 5.0\`).

You can also export a Blender script (`.py`), open it in Blender's **Scripting** tab and press **Run**.

## If something goes wrong

- **Nothing happens when I start it:** wait 10–20 seconds the first time. Windows checks the new
  files, and antivirus programs may scan them.
- **The 3D view is black or the app closes at once:** update your graphics card driver.
  Panchromium needs OpenGL 3.2 or newer, which every PC from the last ten years has.
  On remote desktops and some virtual machines, OpenGL may be missing.
- **Antivirus removes Panchromium.exe:** this is a false alarm. It sometimes happens with new
  unsigned programs. Restore the file and add an exception, or use the other download.

Please report problems on the GitHub **Issues** page. Include your Windows version and what you did.

---

*Using Python already? You can also run Panchromium from the source code. See "Install and run"
in [README.md](README.md).*
