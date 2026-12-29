# conda create -n paw310 python=3.10 -y
source ~/.bashrc
conda activate paw310

cd /home/weihao/Policy-WorldModel-Agent

pip install torch==2.8.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu129
pip install ~/whl/vllm-0.11.0+cu129-cp38-abi3-manylinux1_x86_64.whl
pip install ~/whl/flash_attn-2.8.3+cu12torch2.8cxx11abiFALSE-cp310-cp310-linux_x86_64.whl


pip install -r requirements.txt

pip install -e .