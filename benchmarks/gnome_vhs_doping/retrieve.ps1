param([Parameter(Mandatory)][ValidateSet("gpu","ifc_222","qe","dense")][string]$Stage)
$ErrorActionPreference="Stop"
$server = "xin.chen@hpclogin.sdiat.cn"
$identity = "C:/Users/DELL/.ssh/hpclogin_sdiat_ed25519"
$folder = "/public/home/xin.chen/running/PxD_EPC/gnome_vhs_doping"
Push-Location $PSScriptRoot
try {
    "cd $folder && bash collect.sh $Stage" | ssh -i $identity $server 'tr -d "\r" | bash -l'
    if ($LASTEXITCODE) { throw 'Remote packaging failed' }
    scp -O -i $identity "${server}:$folder/$Stage.tgz" "${server}:$folder/$Stage.tgz.sha256" .
    if ($LASTEXITCODE) { throw 'Transfer failed' }
    if ((Get-FileHash "$Stage.tgz").Hash -ne ((Get-Content "$Stage.tgz.sha256") -split " ")[0]) {throw 'Wrong SHA-256'}
    tar -xzf "$Stage.tgz"
    if ($LASTEXITCODE) {throw 'Unpack failed'}
    Remove-Item -LiteralPath "$Stage.tgz"
} finally { Pop-Location }
