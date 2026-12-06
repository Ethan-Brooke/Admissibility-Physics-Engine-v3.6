# Render the website's existing type and color palette into a social preview.
Add-Type -AssemblyName System.Drawing
$assetDir = Join-Path $PSScriptRoot '..\assets'
$bitmap = [System.Drawing.Bitmap]::new(1200,630)
$graphics = [System.Drawing.Graphics]::FromImage($bitmap)
$graphics.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
$graphics.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
function Brush([string]$hex) { [System.Drawing.SolidBrush]::new([System.Drawing.ColorTranslator]::FromHtml($hex)) }
$bg = Brush '#fbf8f0'; $ink = Brush '#012a35'; $teal = Brush '#087f82'; $muted = Brush '#44535a'; $accent = Brush '#b23e0b'
$graphics.FillRectangle($bg,0,0,1200,630)
$graphics.FillRectangle($accent,64,58,42,4)
$label = [System.Drawing.Font]::new('Consolas',21,[System.Drawing.FontStyle]::Regular,[System.Drawing.GraphicsUnit]::Pixel)
$title = [System.Drawing.Font]::new('Segoe UI',76,[System.Drawing.FontStyle]::Bold,[System.Drawing.GraphicsUnit]::Pixel)
$body = [System.Drawing.Font]::new('Segoe UI',27,[System.Drawing.FontStyle]::Regular,[System.Drawing.GraphicsUnit]::Pixel)
$graphics.DrawString('RESEARCH BY ETHAN BROOKE',$label,$teal,64,84)
$graphics.DrawString('Admissibility',$title,$ink,58,162)
$graphics.DrawString('Physics',$title,$ink,58,254)
$graphics.DrawString('Papers · Supplements · Research code',$body,$muted,64,400)
$graphics.DrawString('admissibilityphysics.com',$label,$teal,64,540)
$pen = [System.Drawing.Pen]::new([System.Drawing.ColorTranslator]::FromHtml('#087f82'),2)
$softpen = [System.Drawing.Pen]::new([System.Drawing.ColorTranslator]::FromHtml('#dfd5bd'),1)
$graphics.DrawEllipse($softpen,820,165,290,290)
$graphics.DrawEllipse($pen,850,195,230,230)
$graphics.DrawEllipse($softpen,885,230,160,160)
$graphics.DrawLine($pen,965,195,965,285)
$graphics.DrawLine($pen,965,335,965,425)
$graphics.DrawLine($pen,850,310,940,310)
$graphics.DrawLine($pen,990,310,1080,310)
$graphics.FillEllipse($accent,953,298,24,24)
$graphics.DrawLine($softpen,64,505,1136,505)
$bitmap.Save((Join-Path $assetDir 'corpus-share.png'),[System.Drawing.Imaging.ImageFormat]::Png)
$graphics.Dispose();$bitmap.Dispose()
$bg.Dispose();$ink.Dispose();$teal.Dispose();$muted.Dispose();$accent.Dispose()
$label.Dispose();$title.Dispose();$body.Dispose();$pen.Dispose();$softpen.Dispose()
Write-Output 'Rendered corpus-share.png (1200 x 630).'

