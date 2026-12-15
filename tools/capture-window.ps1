# Saves one process's main window to a PNG, for checking the window on
# Windows without taking over the screen: no screen capture, no input, and
# the window may be behind others.
#
#   $p = Start-Process C:\lc\release\livecap.exe -PassThru; Start-Sleep 5
#   tools\capture-window.ps1 -ProcessId $p.Id -Out window.png
#   $p.CloseMainWindow()    # closes it as the close button would
param(
    [Parameter(Mandatory)][int]$ProcessId,
    [Parameter(Mandatory)][string]$Out
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
Add-Type @'
using System;
using System.Runtime.InteropServices;
public static class LivecapWindow {
    [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
    [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
    [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr h, IntPtr dc, uint flags);
    [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
}
'@
# Without this, the rectangle is scaled on high-DPI screens and the image is cut off.
[LivecapWindow]::SetProcessDPIAware() | Out-Null
$h = (Get-Process -Id $ProcessId).MainWindowHandle
if ($h -eq [IntPtr]::Zero) { throw "process $ProcessId has no main window (yet?)" }
$r = New-Object LivecapWindow+RECT
[LivecapWindow]::GetWindowRect($h, [ref]$r) | Out-Null
$bmp = New-Object System.Drawing.Bitmap ($r.R - $r.L), ($r.B - $r.T)
$g = [System.Drawing.Graphics]::FromImage($bmp)
$dc = $g.GetHdc()
# 2 = PW_RENDERFULLCONTENT: without it, GPU-drawn windows such as egui's come out black.
[LivecapWindow]::PrintWindow($h, $dc, 2) | Out-Null
$g.ReleaseHdc($dc); $g.Dispose()
$Out = [IO.Path]::GetFullPath($Out)
$bmp.Save($Out, [System.Drawing.Imaging.ImageFormat]::Png); $bmp.Dispose()
"saved $Out ($($r.R - $r.L)x$($r.B - $r.T))"
