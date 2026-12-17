# Export the report to PDF with Microsoft Word (Windows only).
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\docx_to_pdf.ps1
param(
    [string]$Docx = "reports\Freight_Rate_Model_Report.docx",
    [string]$Pdf  = "reports\Freight_Rate_Model_Report.pdf"
)
$docxPath = (Resolve-Path $Docx).Path
$pdfPath  = Join-Path (Resolve-Path (Split-Path $Pdf -Parent)).Path (Split-Path $Pdf -Leaf)
$word = New-Object -ComObject Word.Application
$word.Visible = $false
try {
    $doc = $word.Documents.Open($docxPath, $false, $true)
    $doc.ExportAsFixedFormat([string]$pdfPath, 17)   # 17 = wdExportFormatPDF
    $doc.Close($false)
    Write-Output "wrote $pdfPath"
} finally {
    $word.Quit()
}
