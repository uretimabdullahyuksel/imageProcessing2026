cd /d/git/imageProcessing/projects/contactControl/tools
P=/d/git/venv/Scripts/python.exe
for cfg in "D_effb0_rig effb0 224 12 rig" "B_mnv3l_rig mnv3l 224 12 rig"; do
  s=$(date +%s); $P exp_cls.py $cfg > /dev/null 2>../research/err_${cfg%% *}.txt; echo "$cfg $(( ($(date +%s)-s)/60 )) dk" >> ../research/queue2.log
done
