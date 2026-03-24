


# '../experiment/1000_lora' is your config path, examples is correct
#python ../util/evaluate_ood.py --work_dir '../experiment/full_train_full_test_15x/pwc_lora_comp'
#python ../util/evaluate_iid.py --work_dir '../experiment/full_train_full_test_15x/pwc_lora_comp'

# =========================================== 15x ==============================================================
# pwc_vanilla
python ./pwc_evaluator.py --work_dir   '../experiment/full_train_full_test_15x/pwc_vanilla' --batch_size 1


# pwc_lora_comp
python ./instruction_trainer.py --work_dir   '../experiment/full_train_full_test_15x/pwc_lora_comp' --port 14527
python ./pwc_evaluator.py --work_dir   '../experiment/full_train_full_test_15x/pwc_lora_comp' --batch_size 1


# pwc_comp
python ./instruction_trainer.py --work_dir   '../experiment/full_train_full_test_15x/pwc_comp' --port 14527
python ./pwc_evaluator.py --work_dir   '../experiment/full_train_full_test_15x/pwc_comp' --batch_size 1


# pwc_comp_test
python ./instruction_trainer.py --work_dir   '../experiment/full_train_full_test_15x/pwc_comp_test' --port 14527
python ./pwc_evaluator.py --work_dir   '../experiment/full_train_full_test_15x/pwc_comp_test' --batch_size 1

# pwc_vanilla_test
python ./pwc_evaluator.py --work_dir   '../experiment/full_train_full_test_15x/pwc_vanilla_test' --batch_size 1

# =========================================== 5x ==============================================================

# pwc_vanilla
python ./pwc_evaluator.py --work_dir   '../experiment/full_train_full_test_5x/pwc_vanilla' --batch_size 1

# pwc_comp
python ./instruction_trainer.py --work_dir   '../experiment/full_train_full_test_5x/pwc_comp' --port 14527
python ./pwc_evaluator.py --work_dir   '../experiment/full_train_full_test_5x/pwc_comp' --batch_size 1




# ====== qmsum ============
python ./qmsum_prepare_data.py

# vanilla-qmsum
CUDA_VISIBLE_DEVICES=0,1,2,3 python ./qmsum_evaluator.py --work_dir   '/mnt/zhaorunsong/xjy/SAC-T/C-TTT-master/experiment/vanilla/qmsum' --batch_size 1

# 15x-ICAE-nottt-qmsum
CUDA_VISIBLE_DEVICES=0,1,2,3 python ./qmsum_evaluator.py --work_dir   '/mnt/zhaorunsong/xjy/SAC-T/C-TTT-master/experiment/15x/ICAE/nottt/qmsum' --batch_size 1

# 15x-SAC-nottt-qmsum
CUDA_VISIBLE_DEVICES=0,1,2,3 python ./qmsum_evaluator.py --work_dir   '/mnt/zhaorunsong/xjy/SAC-T/C-TTT-master/experiment/15x/SAC/nottt/qmsum' --batch_size 1

# 15x-ICAE-offlinettt-qmsum

# 15x-SAC-offlinettt-qmsum

# debug mrqa SAC
CUDA_VISIBLE_DEVICES=0,1,2,3 python ./instruction_evaluator.py --work_dir   '/mnt/zhaorunsong/xjy/SAC-T/C-TTT-master/experiment/debug/SAC' --batch_size 1

# 5x-SAC-nottt-qmsum
CUDA_VISIBLE_DEVICES=0,1,2,3 python ./qmsum_evaluator.py --work_dir   '/mnt/zhaorunsong/xjy/SAC-T/C-TTT-master/experiment/5x/SAC/nottt/qmsum' --batch_size 1
