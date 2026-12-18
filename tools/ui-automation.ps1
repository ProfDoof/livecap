# Reads or works a process's window through UI Automation, as a screen reader
# does, for checking the window on Windows without the mouse or keyboard.
#
#   tools\ui-automation.ps1 -ProcessId $p.Id                       # list controls
#   tools\ui-automation.ps1 -ProcessId $p.Id -Action invoke -Name '▶ Start'
#   tools\ui-automation.ps1 -ProcessId $p.Id -Action expand -Type ComboBox -Name 'Into'
#   tools\ui-automation.ps1 -ProcessId $p.Id -Action set -Type Edit -Value 'span'
#   tools\ui-automation.ps1 -ProcessId $p.Id -Action toggle -Type CheckBox -Name 'French (fr)'
#
# -Action: list | invoke | toggle | select (radio buttons) | expand | collapse
# | set. -Name is the control's exact name; -Type narrows to one control type.
# A control's state may read as before for a frame after acting on it.
param(
    [Parameter(Mandatory)][int]$ProcessId,
    [string]$Action = 'list',
    [string]$Name,
    # Only elements of this control type, such as CheckBox or RadioButton.
    [string]$Type,
    # For -Action set: the text to put in the element (with -Type Edit and no -Name, the first text box).
    [string]$Value
)
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
$A = [System.Windows.Automation.AutomationElement]
# From the window handle: searching the whole desktop times out when another
# program's window does not answer.
$h = (Get-Process -Id $ProcessId).MainWindowHandle
if ($h -ne [IntPtr]::Zero) {
    $windows = @($A::FromHandle($h))
} else {
    $cond = New-Object System.Windows.Automation.PropertyCondition($A::ProcessIdProperty, $ProcessId)
    $windows = $A::RootElement.FindAll([System.Windows.Automation.TreeScope]::Children, $cond)
}
if ($Action -eq 'list') {
    $all = foreach ($w in $windows) { $w.FindAll([System.Windows.Automation.TreeScope]::Descendants, [System.Windows.Automation.Condition]::TrueCondition) }
    $all | % {
        $v = ''
        try { $v = $_.GetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern).Current.Value } catch {}
        "{0} | {1}{2}" -f $_.Current.ControlType.ProgrammaticName.Replace('ControlType.', ''), $_.Current.Name, $(if ($v) { " = $v" } else { '' })
    } | ? { $_ -notmatch '\|\s*$' }
    exit
}
$el = $null
foreach ($w in $windows) {
    $byName = if ($Name) { New-Object System.Windows.Automation.PropertyCondition($A::NameProperty, $Name) } else { [System.Windows.Automation.Condition]::TrueCondition }
    if ($Type) {
        $t = [System.Windows.Automation.ControlType]::$Type
        $byType = New-Object System.Windows.Automation.PropertyCondition($A::ControlTypeProperty, $t)
        $byName = New-Object System.Windows.Automation.AndCondition($byName, $byType)
    }
    $el = $w.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $byName)
    if ($el) { break }
}
if (-not $el) { "no element '$Name'"; exit 1 }
switch ($Action) {
    'invoke' { $el.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke() }
    'set' { $el.GetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern).SetValue($Value) }
    'expand' { $el.GetCurrentPattern([System.Windows.Automation.ExpandCollapsePattern]::Pattern).Expand() }
    'collapse' { $el.GetCurrentPattern([System.Windows.Automation.ExpandCollapsePattern]::Pattern).Collapse() }
    'select' { $el.GetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern).Select() }
    'toggle' { $p = $el.GetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern); $p.Toggle(); "now $($p.Current.ToggleState)" }
}
"$Action '$($el.Current.Name)'"
