#!/bin/bash
#eval "$(conda shell.bash hook)"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate tf
#/Users/afarhan/opt/anaconda3/bin/conda activate tf2
#export PYTHONPATH=/home/afarhan@utep.edu/afarhanData/research_dynamic_embedding/crobertob_dynamic_embedding/te_bert_kaggle_co>
export PYTHONPATH="$PWD/models"
start=`date +%s`
rand = 3
for m in {1..11}
do
	for s in {1..8}
	do
		CUDA_VISIBLE_DEVICES="1,0" python ./model_train.py --model $m --sample $s --rand $rand
		sleep 2
	done
done
end=`date +%s`
echo Execution time was `expr $end - $start` seconds.
# sleep 10
# python code/temporal_embeddings/evaluation/get_distances.py --dataset ny_times_tiny
# sleep 10
# python code/temporal_embeddings/runner.py --eval_start 4 --eval_end 4 --dataset ny_times_tiny
# sleep 10
# python code/temporal_embeddings/evaluation/get_distances.py --dataset ny_times_tiny
# sleep 10
# python code/temporal_embeddings/viz/generate_visualizations.py 

# python code/forecasting/runner.py --experiment_id 1 --dataset ny_times_tiny

# python code/forecasting/experiments/get_distances.py --dataset ny_times_tiny
# python code/forecasting/runner.py --eval_start 1 --eval_end 1 --dataset ny_times_tiny
# python code/forecasting/experiments/streamgraph_plots.py --dataset ny_times_tiny
#python code/forecasting/experiments/generate_tables.py --dataset ny_times_tiny
conda deactivate
sleep 10

