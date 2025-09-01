#!/bin/bash
#eval "$(conda shell.bash hook)"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate tf
export PYTHONPATH="$PWD/models"
start=`date +%s`
rand="3"
for m in {9..12}
do
	for s in {8..8}
	do
		CUDA_VISIBLE_DEVICES="1" python ./model_train.py --model $m --sample $s --rand $rand
		sleep 2
	done
done
end=`date +%s`
echo Execution time was `expr $end - $start` seconds.

conda deactivate
sleep 10

