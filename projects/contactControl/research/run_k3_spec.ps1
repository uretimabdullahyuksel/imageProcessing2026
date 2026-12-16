# 40xx (3 kontak) icin ayri model denemeleri + v6 referansi. Log: research/run_k3_spec.log (ASCII)
Set-Location "D:\git\imageProcessing\projects\contactControl"
function Note($s) { $s | Out-File -Append -Encoding ascii research/run_k3_spec.log }
$env:NCONT = "4"; python tools/eval_tray.py models/kontak_cls.onnx *> research/eval_v6_ref.out; Note "v6ref tamam"
function Run-Spec($name, $epochs, $k3w) {
    $env:K3_W = $k3w; $env:NCONT = "4"; Remove-Item Env:K3_ONLY_TEST -ErrorAction SilentlyContinue
    python tools/exp_cls.py $name mnv3l 224 $epochs finetune2 models/kontak_cls_v6.pt *> "research/exp_$name.out"
    $env:NCONT = "3"; $env:K3_ONLY_TEST = "1"; python tools/eval_k3.py "research/exp/$name/kontak_cls.onnx" *> "research/eval_k3_$name.out"
    Note "$name tamam"
}
Run-Spec "S1_k3w4" 4 "4"
Run-Spec "S2_k3w4e8" 8 "4"
Note "BITTI"
