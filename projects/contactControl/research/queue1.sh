cd /d/git/imageProcessing/projects/contactControl/tools
P=/d/git/venv/Scripts/python.exe
for cfg in "A_mnv3s128 mnv3s 128 12" "B_mnv3l224 mnv3l 224 12" "E_mnv3l224g mnv3l 224 12 gray" "C_r18_224 r18 224 12" "D_effb0_224 effb0 224 12"; do
  s=$(date +%s); $P exp_cls.py $cfg > /dev/null 2>../research/err_${cfg%% *}.txt; echo "$cfg $(( ($(date +%s)-s)/60 )) dk" >> ../research/queue1.log
done
