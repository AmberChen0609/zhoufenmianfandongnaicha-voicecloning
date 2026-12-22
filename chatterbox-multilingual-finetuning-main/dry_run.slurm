#!/bin/bash
#SBATCH --job-name=chatterbox_dryrun
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a16:1      # 申请一张 A16 显卡
#SBATCH --mem=32G             # 申请 32GB 内存
#SBATCH --time=00:30:00       # 测试跑通只需30分钟内

# 如果你们有虚拟环境（比如 source venv/bin/activate），请在这里取消注释并激活它
# source /opt/shared/week07_venv/bin/activate 

echo "1. 运行音频处理脚本..."
python prepare_data.py

echo "2. 开始微调 Dry Run 测试..."
# 运行 T3 微调脚本，将 dataset_name 指向刚才本地生成的 hk_dataset 文件夹
# 这里的参数调小了 batch size，确保测试时瞬间跑通
python src/finetune_t3.py \
    --output_dir ./checkpoints/dry_run \
    --model_name_or_path ResembleAI/chatterbox \
    --dataset_name ./hk_dataset \
    --train_split_name train \
    --eval_split_size 0.0 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --learning_rate 5e-5 \
    --fp16 True \
    --dataloader_num_workers 2 \
    --do_train \
    --max_steps 10 \
    --text_column_name text_scribe

echo "3. 恭喜！测试运行结束！"