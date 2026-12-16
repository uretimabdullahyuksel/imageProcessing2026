# 3 kontak ince ayar deneyleri (sirali). Hepsi v6'dan baslar; k3_test = ayri cekim oturumlari.
# Her deneyden sonra: 4 kontak tam akis (eval_tray, NCONT=4) + 3 kontak test fotograflari (eval_k3, NCONT=3).
Set-Location "D:\git\imageProcessing\projects\contactControl"
function Run-Exp($name, $epochs, $k3w) {
    $env:K3_W = $k3w; $env:NCONT = "4"; Remove-Item Env:K3_ONLY_TEST -ErrorAction SilentlyContinue
    python tools/exp_cls.py $name mnv3l 224 $epochs finetune2 models/kontak_cls_v6.pt *> "research/exp_$name.out"
    $m = "research/exp/$name/kontak_cls.onnx"
    $env:NCONT = "4"; python tools/eval_tray.py $m *> "research/eval_$name.out"
    $env:NCONT = "3"; $env:K3_ONLY_TEST = "1"; python tools/eval_k3.py $m *> "research/eval_k3_$name.out"
    "$name tamam" | Out-File -Append research/run_k3_exps.log
}
Run-Exp "H3b_k3" 4 "1"
Run-Exp "H3e_k3w05" 4 "0.5"
Run-Exp "H3d_k3e8" 8 "1"
"BITTI" | Out-File -Append research/run_k3_exps.log
