# Drives an installed DxO PhotoLab (8.x) to denoise one photo with its most advanced denoiser and export the
# result as a DNG next to the photo.
#
# DxO offers no command line, so this uses Windows UI Automation to apply RapiderRaw's preset and export the
# photo. Where that preset cannot be used, the denoiser is picked in the Detail palette, which takes a real mouse
# click, as that control ignores automation. Run by RapiderRaw; prints one
# line, "ok <path>" or "error <reason>".
param(
    [Parameter(Mandatory = $true)][string]$Photo,
    [Parameter(Mandatory = $true)][string]$Method,
    [Parameter(Mandatory = $true)][string]$Output,
    [int]$TimeoutSec = 900,
    # a PhotoLab preset that only turns this denoiser on, added by RapiderRaw; without it, the denoiser is
    # picked by hand in the Detail palette
    [string]$Preset = '',
    # PhotoLab was started for this run (it was not open before): it may show its "DxO Hub" window on startup
    [switch]$FreshStart
)
$ErrorActionPreference = 'Stop'
function Fail($reason) {
    # a film strip that was shown for this run is hidden again
    if ($script:shownBrowser -and $script:top) { try { [void](ToggleImageBrowser $script:top) } catch { } }
    Write-Output "error $reason"
    exit 1
}

Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class DxoWin {
    [DllImport("user32.dll")] public static extern bool SetCursorPos(int x, int y);
    [DllImport("user32.dll")] public static extern void mouse_event(uint f, uint dx, uint dy, uint d, UIntPtr e);
    [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int cmd);
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
    [DllImport("user32.dll")] public static extern bool IsIconic(IntPtr h);
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr h, out uint pid);
    [DllImport("kernel32.dll")] public static extern uint GetCurrentThreadId();
    [DllImport("user32.dll")] public static extern bool AttachThreadInput(uint a, uint b, bool attach);
    [DllImport("user32.dll")] public static extern bool SetWindowPos(IntPtr h, IntPtr after, int x, int y, int cx, int cy, uint flags);
    // Windows does not let a background process take the foreground, which is what happens when PhotoLab was
    // already running: attaching to the foreground window's input and flipping the window to topmost and back
    // gets it forward all the same.
    public static void BringToFront(IntPtr h) {
        if (IsIconic(h)) ShowWindow(h, 9);
        uint pid;
        uint foreground = GetWindowThreadProcessId(GetForegroundWindow(), out pid);
        uint me = GetCurrentThreadId();
        if (foreground != me) AttachThreadInput(me, foreground, true);
        SetWindowPos(h, new IntPtr(-1), 0, 0, 0, 0, 0x0003);
        SetWindowPos(h, new IntPtr(-2), 0, 0, 0, 0, 0x0003);
        SetForegroundWindow(h);
        if (foreground != me) AttachThreadInput(me, foreground, false);
    }
    public static void Click(int x, int y) {
        SetCursorPos(x, y);
        mouse_event(2, 0, 0, 0, UIntPtr.Zero);
        mouse_event(4, 0, 0, 0, UIntPtr.Zero);
    }
}
'@

$ae = [System.Windows.Automation.AutomationElement]
$Scope = [System.Windows.Automation.TreeScope]
$Types = [System.Windows.Automation.ControlType]
$walker = [System.Windows.Automation.TreeWalker]::ControlViewWalker
$selItem = [System.Windows.Automation.SelectionItemPattern]::Pattern
$invoke = [System.Windows.Automation.InvokePattern]::Pattern
$expand = [System.Windows.Automation.ExpandCollapsePattern]::Pattern
$toggle = [System.Windows.Automation.TogglePattern]::Pattern
function Prop($prop, $value) { [System.Windows.Automation.PropertyCondition]::new($prop, $value) }
# PhotoLab's history panel lists the corrections by name too ("DeepPRIME XD/XD2s", ...): a name is looked up
# among the palettes, never in the history
function InHistory($el) {
    for ($p = $walker.GetParent($el); $p; $p = $walker.GetParent($p)) {
        if ($p.Current.AutomationId -eq 'HistoryListBox') { return $true }
    }
    $false
}
function InPalettes($root, $name) {
    $root.FindAll($Scope::Descendants, (Prop $ae::NameProperty $name)) |
        Where-Object { -not (InHistory $_) } | Select-Object -First 1
}

# A freshly started PhotoLab can show its "DxO Hub" window (news and offers) over the main window. It blocks
# the main window, so it is closed as soon as it shows. Only looked for when PhotoLab was started for this run.
function CloseHub($window) {
    if (-not $FreshStart -or -not $window) { return }
    try {
        $hub = $window.FindFirst($Scope::Descendants, (Prop $ae::NameProperty 'DxO Hub'))
        if (-not $hub) { return }
        $close = $hub.FindAll($Scope::Descendants, (Prop $ae::NameProperty 'Close')) |
            Where-Object { $_.Current.ControlType -eq $Types::Button } | Select-Object -First 1
        if ($close) { $close.GetCurrentPattern($invoke).Invoke(); Start-Sleep 1 }
    } catch { }
}

# View > Show/Hide image browser: shows or hides the film strip
function ToggleImageBrowser($window) {
    $view = $window.FindFirst($Scope::Descendants, (Prop $ae::AutomationIdProperty 'MenuView'))
    if (-not $view) { return $false }
    $view.GetCurrentPattern($expand).Expand()
    Start-Sleep 1
    $item = $view.FindAll($Scope::Descendants, (Prop $ae::NameProperty 'Show/Hide image browser')) |
        Where-Object { $_.Current.ControlType -eq $Types::MenuItem } | Select-Object -First 1
    if (-not $item) { $view.GetCurrentPattern($expand).Collapse(); return $false }
    $item.GetCurrentPattern($invoke).Invoke()
    Start-Sleep 2
    return $true
}

# PhotoLab is started by RapiderRaw with the photo as its argument. It shows a splash window first and its
# real window some time later, so the real window is looked for until it is there and names the photo in
# its film strip: it is the one with the Customize button. A hidden film strip is shown so the photo can be
# found, and hidden again at the end.
$stem = [IO.Path]::GetFileName($Photo)
$proc = $null
$top = $null
$sawProcess = $false
$wasMinimized = $false
$shownBrowser = $false
$deadline = (Get-Date).AddSeconds(300)
while ((Get-Date) -lt $deadline -and -not $top) {
    foreach ($p in @(Get-Process -Name 'DxO.PhotoLab*' -ErrorAction SilentlyContinue)) {
        $sawProcess = $true
        # a minimized window does not show its contents to automation
        if ($p.MainWindowHandle -ne 0 -and [DxoWin]::IsIconic($p.MainWindowHandle)) {
            $wasMinimized = $true
            [void][DxoWin]::ShowWindow($p.MainWindowHandle, 9)
        }
        foreach ($w in @($ae::RootElement.FindAll($Scope::Children, (Prop $ae::ProcessIdProperty $p.Id)))) {
            try {
                if (-not $w.FindFirst($Scope::Descendants, (Prop $ae::AutomationIdProperty 'CustomizeButton'))) { continue }
                CloseHub $w
                if (-not $shownBrowser -and -not $w.FindFirst($Scope::Descendants, (Prop $ae::AutomationIdProperty 'FilmStrip'))) {
                    $shownBrowser = ToggleImageBrowser $w
                }
                foreach ($t in $w.FindAll($Scope::Descendants, (Prop $ae::ControlTypeProperty $Types::Text))) {
                    if ($t.Current.Name -like "*$stem") { $top = $w; $proc = $p; break }
                }
            } catch { }
            if ($top) { break }
        }
        if ($top) { break }
    }
    if (-not $top) { Start-Sleep 1 }
}
if (-not $top) {
    if ($sawProcess) { Fail 'PhotoLab did not open the photo' } else { Fail 'PhotoLab did not open' }
}
$hwnd = [IntPtr]$top.Current.NativeWindowHandle
[DxoWin]::BringToFront($hwnd)

# Nothing but a preset and the DNG export, from the menus of the Customize view.
$customize = $top.FindFirst($Scope::Descendants, (Prop $ae::AutomationIdProperty 'CustomizeButton'))
$customizeView = $customize.GetCurrentPattern($selItem)
if (-not $customizeView.Current.IsSelected) { $customizeView.Select(); Start-Sleep 2 }
CloseHub $top

# 1. The preset: RapiderRaw's own one, which turns on the denoiser and nothing else. A PhotoLab that does not
# have it gets "No correction", which switches everything off, and the denoiser is turned on after it.
$imageMenu = $top.FindAll($Scope::Descendants, (Prop $ae::NameProperty 'Image')) |
    Where-Object { $_.Current.ControlType -eq $Types::MenuItem } | Select-Object -First 1
if (-not $imageMenu) { Fail 'the Image menu was not found' }
$imageMenu.GetCurrentPattern($expand).Expand()
Start-Sleep 1
$applyPreset = $imageMenu.FindAll($Scope::Descendants, (Prop $ae::NameProperty 'Apply a preset')) |
    Where-Object { $_.Current.ControlType -eq $Types::MenuItem } | Select-Object -First 1
if ($applyPreset) {
    $applyPreset.GetCurrentPattern($expand).Expand()
    Start-Sleep 1
}
# the preset entries carry their name in a text inside the menu item
function FindPreset($name) {
    if (-not $applyPreset -or -not $name) { return $null }
    $applyPreset.FindAll($Scope::Children, (Prop $ae::ControlTypeProperty $Types::MenuItem)) |
        Where-Object { $_.FindFirst($Scope::Descendants, (Prop $ae::NameProperty $name)) } |
        Select-Object -First 1
}
$entry = FindPreset $Preset
$denoiserIsSet = [bool]$entry
if (-not $entry) { $entry = FindPreset '6 - No correction' }
if (-not $entry) {
    try { if ($applyPreset) { $applyPreset.GetCurrentPattern($expand).Collapse() } } catch { }
    try { $imageMenu.GetCurrentPattern($expand).Collapse() } catch { }
    Fail "PhotoLab's 'No correction' preset was not found"
}
$entry.GetCurrentPattern($invoke).Invoke()
Start-Sleep 3

# 2. Only without RapiderRaw's preset: the denoiser, in the Detail palette, the only one that is opened.
# "No correction" switched it off too.
if (-not $denoiserIsSet) {
    # the palette tabs (Light, Color, Detail, ...) are the list that holds the Light tab; other lists in the
    # window, like the history and the film strip, hold list items too
    $lightTab = $top.FindFirst($Scope::Descendants, (Prop $ae::AutomationIdProperty 'LightCorrectionsFilterListViewItem'))
    if (-not $lightTab) { Fail 'the palette tabs were not found' }
    $tabs = $walker.GetParent($lightTab).FindAll($Scope::Children, (Prop $ae::ControlTypeProperty $Types::ListItem))
    if ($tabs.Count -lt 3) { Fail 'the Detail palette tab was not found' }
    $tabs[2].GetCurrentPattern($selItem).Select()
    Start-Sleep 3
    $denoiseTitle = InPalettes $top 'Denoising & Demosaicing'
    if (-not $denoiseTitle) { Fail 'the denoising palette was not found' }
    $denoiseSwitch = $walker.GetParent($denoiseTitle).FindFirst($Scope::Children, (Prop $ae::AutomationIdProperty 'Activate'))
    if (-not $denoiseSwitch) { Fail 'the denoising palette switch was not found' }
    $switch = $denoiseSwitch.GetCurrentPattern($toggle)
    if ($switch.Current.ToggleState -ne 'On') { $switch.Toggle(); Start-Sleep 2 }
    if ($switch.Current.ToggleState -ne 'On') { Fail 'the denoising palette could not be switched on' }

    # the denoiser: a real click, as automation alone does not make PhotoLab apply it
    $label = InPalettes $top $Method
    if (-not $label) { Fail "denoiser '$Method' is not offered by this PhotoLab" }
    $radio = $walker.GetParent($label)
    if (-not $radio.Current.IsEnabled) { Fail "denoiser '$Method' is not available in this PhotoLab edition" }

    # The click only counts if PhotoLab's window is what is under the pointer, so it is brought forward and
    # checked first; a click that did not take is repeated.
    function ClickRadio {
        $rect = $radio.Current.BoundingRectangle
        $x = [int]($rect.X + 20)
        $y = [int]($rect.Y + $rect.Height / 2)
        for ($try = 0; $try -lt 4; $try++) {
            [DxoWin]::BringToFront($hwnd)
            Start-Sleep 1
            $under = $ae::FromPoint([System.Windows.Point]::new($x, $y))
            if ($under -and $under.Current.ProcessId -eq $proc.Id) {
                [DxoWin]::Click($x, $y)
                return $true
            }
        }
        return $false
    }
    $selected = $radio.GetCurrentPattern($selItem).Current.IsSelected
    for ($attempt = 0; $attempt -lt 3 -and -not $selected; $attempt++) {
        CloseHub $top
        if (-not (ClickRadio)) { Fail 'PhotoLab is covered by another window that could not be moved aside' }
        Start-Sleep 4
        $selected = $radio.GetCurrentPattern($selItem).Current.IsSelected
    }
    if (-not $selected) { Fail 'the denoiser could not be selected' }

    # Picking a DeepPRIME denoiser switches Chromatic Aberration and Unsharp Mask back on. Both are in the palette
    # that is open already, so they are switched off here, without going through the other ones.
    foreach ($switchEl in $top.FindAll($Scope::Descendants, (Prop $ae::AutomationIdProperty 'Activate'))) {
        $names = ($walker.GetParent($switchEl).FindAll($Scope::Children, [System.Windows.Automation.Condition]::TrueCondition) |
            ForEach-Object { $_.Current.Name } | Where-Object { $_ -and $_ -ne '?' }) -join ' / '
        if ($names -match 'Denoising') { continue }
        $state = $switchEl.GetCurrentPattern($toggle)
        if ($state.Current.ToggleState -eq 'On') { $state.Toggle(); Start-Sleep 1 }
    }
}

# 3. File > Export to disk
CloseHub $top
$file =$top.FindFirst($Scope::Descendants, (Prop $ae::AutomationIdProperty 'MenuFile'))
$file.GetCurrentPattern($expand).Expand()
Start-Sleep 1
$item = $file.FindAll($Scope::Descendants, (Prop $ae::NameProperty 'Export to disk')) |
    Where-Object { $_.Current.ControlType -eq $Types::MenuItem } | Select-Object -First 1
if (-not $item) { Fail 'export menu not found' }
$item.GetCurrentPattern($invoke).Invoke()
Start-Sleep 3
$dlg = $top.FindFirst($Scope::Children, (Prop $ae::NameProperty 'Export to disk - Options'))
if (-not $dlg) { Fail 'export options did not open' }
# on a failure the export dialog is closed, not left open over PhotoLab
function CancelExport {
    try {
        $cancel = $dlg.FindAll($Scope::Descendants, (Prop $ae::NameProperty 'Cancel')) |
            Where-Object { $_.Current.ControlType -eq $Types::Button } | Select-Object -First 1
        if ($cancel) { $cancel.GetCurrentPattern($invoke).Invoke() }
    } catch { }
}

# only the DNG output ticked, going to the photo's own folder
$list = $dlg.FindAll($Scope::Descendants, (Prop $ae::ControlTypeProperty $Types::ListItem))
$dngItem = $null
foreach ($li in $list) {
    $name = $li.FindFirst($Scope::Descendants, (Prop $ae::AutomationIdProperty 'NameTextBlock'))
    $box = $li.FindFirst($Scope::Descendants, (Prop $ae::AutomationIdProperty 'OutputSettingCheckBox'))
    if (-not $name -or -not $box) { continue }
    $isDng = ($name.Current.Name -eq 'DNG')
    $tp = $box.GetCurrentPattern($toggle)
    if ($isDng -ne ($tp.Current.ToggleState -eq 'On')) { $tp.Toggle() }
    if ($isDng) { $dngItem = $li }
}
if (-not $dngItem) { CancelExport; Fail 'no DNG output option in PhotoLab' }
$dngItem.GetCurrentPattern($selItem).Select()
Start-Sleep 2
$combos = $dlg.FindAll($Scope::Descendants, (Prop $ae::ControlTypeProperty $Types::ComboBox))
function Selected($combo) {
    ($combo.GetCurrentPattern([System.Windows.Automation.SelectionPattern]::Pattern).Current.GetSelection() | Select-Object -First 1).Current.Name
}
$format = Selected $combos[0]
if ($format -notmatch 'Dng') { CancelExport; Fail "the DNG output option is set to '$format'" }
# RapiderRaw finds the DNG next to the photo, so the DNG output goes to the photo's own folder
if ((Selected $combos[1]) -notmatch 'OriginalFolder') {
    $combos[1].GetCurrentPattern($expand).Expand()
    Start-Sleep 1
    $original = $combos[1].FindAll($Scope::Descendants, (Prop $ae::ControlTypeProperty $Types::ListItem)) |
        Where-Object { $_.Current.Name -eq 'OriginalFolder' } | Select-Object -First 1
    if ($original) { $original.GetCurrentPattern($selItem).Select() }
    $combos[1].GetCurrentPattern($expand).Collapse()
    Start-Sleep 1
}
$where = Selected $combos[1]
if ($where -notmatch 'OriginalFolder') { CancelExport; Fail "the DNG output could not be set to the photo's own folder ('$where')" }

# a leftover from an earlier run would make PhotoLab number the new file instead
Remove-Item -LiteralPath $Output -Force -ErrorAction SilentlyContinue
$button = $dlg.FindAll($Scope::Descendants, (Prop $ae::NameProperty 'Export')) |
    Where-Object { $_.Current.ControlType -eq $Types::Button } | Select-Object -First 1
$button.GetCurrentPattern($invoke).Invoke()

# wait for the file to appear and stop growing
$last = -1
$stable = 0
$deadline = (Get-Date).AddSeconds($TimeoutSec)
while ((Get-Date) -lt $deadline) {
    Start-Sleep 2
    $f = Get-Item -LiteralPath $Output -ErrorAction SilentlyContinue
    if ($f -and $f.Length -gt 0) {
        if ($f.Length -eq $last) { $stable++ } else { $stable = 0; $last = $f.Length }
        if ($stable -ge 3) { break }
    }
}
if (-not (Test-Path -LiteralPath $Output) -or $stable -lt 3) { Fail 'PhotoLab did not finish the export in time' }
# an export PhotoLab could not finish leaves the pixels without the DNG header
$head = New-Object byte[] 4
$fs = [System.IO.File]::Open($Output, 'Open', 'Read', 'ReadWrite')
try { [void]$fs.Read($head, 0, 4) } finally { $fs.Close() }
$magic = [System.Text.Encoding]::ASCII.GetString($head)
if ($magic -ne "II*`0" -and $magic -ne "MM`0*") {
    Remove-Item -LiteralPath $Output -Force -ErrorAction SilentlyContinue
    Fail 'PhotoLab could not finish writing the DNG (its export failed)'
}

# The DNG is ready: RapiderRaw opens it on this line, without waiting for PhotoLab to close
Write-Output "ok $Output"

# put the window back the way it was found; nothing that goes wrong from here on matters to the result
try { if ($shownBrowser) { [void](ToggleImageBrowser $top) } } catch { }
if ($wasMinimized) { [void][DxoWin]::ShowWindow($proc.MainWindowHandle, 6) }
# PhotoLab was only needed for the denoising: it is closed once the DNG is there
try {
    $proc.Refresh()
    if (-not $proc.HasExited) {
        [void]$proc.CloseMainWindow()
        # RapiderRaw starts no other run before this ends: a PhotoLab that is closing does not open a photo
        [void]$proc.WaitForExit(90000)
    }
} catch { }
